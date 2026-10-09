# May 2026 workstreams: RAG removal and Hermes call-engine planning

This record separates two historical workstreams whose plans were stored in
this checkout. It is a source-linked account of plan intent and selected
reviewed/local evidence, not a current task board, product status report, or
certification. `LOCAL_ONLY` means present in this working tree; release
inclusion is not established. Dates below come from the documents, not file
timestamps.

## RAG removal in `voice-agent-v5`

- **Source date:** 2026-05-06, from the `.sisyphus` boulder `started_at` and
  task records.
- **Declared target repository:** `voice-agent-v5`.
- **Status:** Historical plan intent with a limited local artifact check.
  The plan sets a non-RAG baseline as its goal. Its boulder `active_plan` is
  May history only. A public Task 1 check validates the planned removal
  manifest, not the completion of every planned change or product-wide
  verification. The project guide separately states that in-repo RAG was
  intentionally removed. Broader completion and runtime/product certification
  are **UNKNOWN** from these selected sources.
- **Primary sources:** [RAG-removal plan](../../../.sisyphus/plans/rag-removal-stabilization.md),
  [bounded Task 1 manifest check](../../../.sisyphus/evidence/task-1-rag-removal-manifest.txt),
  and [current guide's historical disposition](../../project_master_guide.md).
  The plan's referenced boulder is `.sisyphus/boulder.json` (May state only).

The plan's intent was to remove current in-repository RAG implementations and
retain `search_knowledge_base` as a future-compatible seam. The tool is
non-RAG: it may query simple textual knowledge records when configured, or
report that search is unconfigured. This does not restore RAG; external RAG
integration remains future work and is not integrated here.

The linked Task 1 artifact reports that the removal manifest has the expected
categories and path entries. That is evidence for the manifest check only.
Any plan `completed` task or May `active_plan` value is scoped to that historical
work record. Neither proves whole-product completion, live operation, or
certification.

## Hermes Pipecat and phone-call planning

- **Source date:** 2026-05-28 for the original phone-call plan and data-rich
  execution plan; 2026-05-29 for the Pipecat conversation-agent plan and its
  work-start notes.
- **Declared target repository:** `../hermes-call-engine`, resolved relative
  to this `voice-agent-v5` checkout. The plans are stored here as planning
  artifacts; they explicitly target the sibling repository. `voice-agent-v5`
  is described as reference-only for Pipecat/runtime concepts.
- **Status:** Historical plans plus selected local verification notes. The
  Pipecat plan defines a Hermes-owned `ConversationAgent`, Twilio media path,
  fake-provider tests, and optional real provider wiring. The phone-call plans
  define a standalone call engine and Twilio-first scope. Selected local
  evidence records targeted tests, while live provider/PSTN operation and
  certification are **UNKNOWN** here. The plans' task checkboxes or boulder
  `completed` entries do not establish product-wide completion, live operation,
  or certification.
- **Primary sources:** [Pipecat conversation-agent plan](../../../.omo/plans/hermes-pipecat-conversation-agent.md),
  [phone-call plan](../../../.omo/plans/hermes-phone-calls-tool.md),
  [data-rich phone-call plan](../../../.omo/plans/hermes-phone-calls-tool-data-rich.md),
  [local-provider test receipt](../../../.omo/evidence/task-1-config-local.txt),
  [Twilio message-shape test receipt](../../../.omo/evidence/task-5-twilio-outbound-shapes.txt),
  and [Pipecat work notes](../../../.omo/notepads/hermes-pipecat-conversation-agent/learnings.md).
  The plans' boulder history is in `.omo/boulder.json`; it is not September
  active work.

The Pipecat plan explicitly places Hermes as the call-engine/control-plane
boundary. Its goal is not to transplant the `voice-agent-v5` runtime. It plans
fake-backed CI and marks live Twilio/OpenAI/Cartesia checks as manual, opt-in
evidence. The phone-call plans separately describe the standalone engine,
Twilio scope, MCP control surface, and realtime adapter seam. These are related
Hermes planning artifacts, not part of the RAG-removal plan.

The selected local receipts report targeted automated checks only. They do not
prove a live phone call, live provider readiness, production operation, or
certification in the sibling repository. The current execution state beyond
those cited receipts is **UNKNOWN**. No claim here relies on a raw transcript,
session identifier, or private evidence payload.

## Reading boundary

These are dated historical workstreams, not September active plans. For the
broader provenance and availability limits, see the [agent-records index](../README.md),
[inventory](../inventory.tsv), and [dependency map](../dependencies.md). Original
plans, evidence, ledgers, and the sibling repository were not changed by this
record.
