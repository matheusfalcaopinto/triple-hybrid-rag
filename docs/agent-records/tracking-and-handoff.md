# Tracking proposal and handoff

Observed 2026-09-23. This is a path-specific proposal for a future, separately
authorized documentation selection. It does not describe a tracked release.
The checkout was already broadly dirty, so this inventory does not attribute
unrelated changes. A path's presence or locally resolving links do not establish
that a clean clone contains it.

Start with the [project documentation index](../README.md), then the
[agent-records index](README.md), [timeline](timeline.md),
[contradictions](contradictions.md), and
[archive index](../history/agent-work/README.md). The provenance sources are
the [inventory](inventory.tsv), [dependency map](dependencies.md), and
[status model and rows](status-model.md).

## Document-slice inventory

### Added and modified paths

The plan-produced documents added at their original paths are `docs/README.md`,
`docs/agent-records/README.md`, `docs/agent-records/inventory.tsv`,
`docs/agent-records/dependencies.md`, `docs/agent-records/status-model.md`,
`docs/agent-records/status.tsv`, `docs/agent-records/timeline.md`,
`docs/agent-records/workstreams/2026-05-rag-hermes.md`,
`docs/agent-records/workstreams/2026-08-09-product.md`,
`docs/agent-records/workstreams/2026-09-voice-validation.md`,
`docs/agent-records/contradictions.md`,
`docs/history/agent-work/README.md`, and
`docs/history/agent-work/excluded/deep-research-report-3.md`.

The existing `docs/README.md` was then modified to update its navigation
description. Task 11 also modified exactly these earlier explanatory pages:
`docs/agent-records/README.md`, `docs/agent-records/timeline.md`,
`docs/agent-records/workstreams/2026-09-voice-validation.md`,
`docs/agent-records/contradictions.md`, and
`docs/history/agent-work/README.md`. The Task 12 handoff itself is a new
document. No other source report, project guide, application file, or tool
configuration was modified by this documentation plan, according to the task
receipts. This statement is not an attribution of pre-existing dirty changes.

### Curated records produced by this documentation plan

New public navigation and explanatory records:

- `docs/README.md` — project-document entry index.
- `docs/agent-records/README.md` — provenance and workstream index.
- `docs/agent-records/timeline.md` — dated chronology.
- `docs/agent-records/dependencies.md` — inbound-reference and held-evidence map.
- `docs/agent-records/status-model.md` and `docs/agent-records/status.tsv` — status conventions and bounded results.
- `docs/agent-records/workstreams/2026-05-rag-hermes.md` — May workstreams.
- `docs/agent-records/workstreams/2026-08-09-product.md` — P0/P1 product repair history.
- `docs/agent-records/workstreams/2026-09-voice-validation.md` — validation-suite history.
- `docs/agent-records/contradictions.md` — preferred current orientation and unresolved discrepancies.
- `docs/history/agent-work/README.md` — history and excluded-copy index.
- `docs/history/agent-work/excluded/deep-research-report-3.md` — exact-byte local excluded copy, not a project report.

`docs/agent-records/inventory.tsv` is a plan-produced inventory and remains at
its original path and exact ten-column schema. Its pinned plan digest is the
pre-checkbox value. The current value intentionally differs because the plan
was updated after capture; the recorded 32/33 digest match and Todo 1 `[~]`
remain unresolved. Do not rewrite that historical pin.

### Existing originals and retained source material

Original records were kept at their existing paths. Examples required to follow
the curated map include:

- `.sisyphus/plans/rag-removal-stabilization.md`,
  `.omo/plans/rag-removal-stabilization.md`,
  `.omo/plans/hermes-pipecat-conversation-agent.md`,
  `.omo/plans/hermes-phone-calls-tool.md`, and
  `.omo/plans/hermes-phone-calls-tool-data-rich.md`.
- `.omx/ultragoal/brief.md`, `.omx/plans/finish-project-20260905.md`,
  `.omx/plans/voice-agent-v5-p0-p1-p2-plan.md`, and
  `.omx/plans/call-suite-v4-implementation-20260923.md`.
- `docs/RAIO-X-ESTADO-2026-09-11.md` and
  `docs/RAIO-X-PROGRESSO-2026-09-11.html`, immutable dated snapshots.
- `docs/testing/agent-validation-suite-v4.yaml`,
  `docs/testing/manual-call-suite-v4.md`,
  `docs/testing/reports/2026-09-22-call-suite-integration-gaps.md`, and
  `docs/testing/reports/2026-09-23-call-suite-v4-implementation.md`. The
  runtime-linked suite trio stays at its original path.
- `frontend/BACKEND_LAYER_MVP_PRD.md`,
  `backend/docs/BACKEND_LAYER_MVP_PRD.md`,
  `frontend/CORRELATION_REPORT.md`, and
  `backend/docs/CORRELATION_REPORT.md`. The two correlation reports are
  byte-identical; neither is a removal candidate.
- `docs/project_master_guide.md`, `docs/architecture/README.md`,
  `docs/guides/README.md`, root `README.md`, and other dated source reports
  remain at their originals. Existing modifications are not attributed here.

Contradiction records point to the current project-guide orientation for the
architecture maturity question and to the server-owned runtime contract in the
backend README for the divergent January PRDs. Both PRDs remain unchanged as
dated sources. The current pointer does not rewrite or merge their claims.

The root `deep-research-report (3).md` remains present, excluded from canonical
research navigation, with source disposition `REVIEW_OWNER; leave_unchanged`.
Its two recorded incoming plan references make future removal
`blocked_by_reference`. The archive copy at
`docs/history/agent-work/excluded/deep-research-report-3.md` is `LOCAL_ONLY`,
byte-identical, and not a tracked-release backup or durable backup. It grants
no deletion permission. Leave the original unchanged; any future removal is a
separate owner decision requiring a durable preservation basis and a fresh
reference review. No task-owned source documents were deleted or moved.

### Existing originals requiring owner review

These are not authorized modifications or tracking endorsements:

- `docs/architecture/README.md` and `docs/guides/README.md`: authorship and
  mutability were not established; `REVIEW_OWNER`, leave unchanged. No archive
  copy or rewrite was made.
- `README.md`, `docs/project_master_guide.md`, and
  `backend/docs/BACKEND_LAYER_MVP_PRD.md`: already modified in the observed
  worktree and not attributable from this documentation audit. Review their
  existing changes independently. No optional guide pointer was added.
- Dated or ambiguous source candidates remain under `REVIEW_OWNER` in the
  inventory, including the RAIO-X pair, certification reports and product gap
  report. Retention here does not assert authorship or authorize edits.

Task receipts and notepads are task-workstate records and remain local-only.
They are identified here only by opaque references `LOCAL_TASK_RECEIPTS_T01_T12`
and `LOCAL_TASK_NOTEPADS`; their backing paths are not public tracking
recommendations. A clean clone does not contain local-only task evidence unless
separately included by an authorized process. Do not copy private or raw
evidence to make links appear complete.

## Selective intended-tracking proposal

The following public documentation paths are the proposed minimum coherent
navigation slice, subject to a separate authorization and path-by-path status
recheck. Every new canonical public index and document needed by its links is
included. This list is not staging or commit authorization.

- `docs/README.md`
- `docs/agent-records/README.md`
- `docs/agent-records/inventory.tsv`
- `docs/agent-records/dependencies.md`
- `docs/agent-records/status-model.md`
- `docs/agent-records/status.tsv`
- `docs/agent-records/timeline.md`
- `docs/agent-records/workstreams/2026-05-rag-hermes.md`
- `docs/agent-records/workstreams/2026-08-09-product.md`
- `docs/agent-records/workstreams/2026-09-voice-validation.md`
- `docs/agent-records/contradictions.md`
- `docs/history/agent-work/README.md`
- `docs/agent-records/tracking-and-handoff.md`

The archive-copy path is deliberately excluded from the intended release list.
It remains `LOCAL_ONLY`, not tracked-release evidence or a durable backup, and
is excluded from canonical research. The history index's archive link resolves
in this checkout but will not resolve from a clean clone unless the owner
separately authorizes that exact archive path or a later index update. Owner
review is still required for the root source disposition; no source deletion is
proposed. A clean clone must not be represented as containing this copy.

Do not add private execution state, raw evidence, ignored JSON or logs,
application documents or files to this list by directory-wide selection.
Specifically excluded are `.omo`/`.sisyphus` execution state and receipts,
`.omx/logs/` payloads, `.opencode/` tool configuration, external Codex/OpenCode
transcripts, credentials, binary PDF/XLSX files, application/runtime source,
package and lock files, Git ignores, and CI/tool settings. Ignored JSON/log
artifacts are not being inventoried by private path or content here. These
excluded items are absent from a clean clone unless independently delivered;
their current local presence, if any, proves nothing about release inclusion.

### Opaque local-only evidence excluded from tracking

The existing inventory uses these opaque IDs for private/local evidence, not
public path references:

- `PRIVATE-LOGS-OMX` — ignored, `LOCAL_ONLY` private raw log evidence, including
  referenced JSON and text run artifacts. `.gitignore` ignores the `.omx/logs/`
  family, `*.json`, and `*.log`; no ignored directories or payloads were
  inspected for this correction.
- `PRIVATE-TRANSCRIPTS-EXTERNAL` — private external session transcripts, not
  repository release content.
- `PRIVATE-SISYPHUS-EVIDENCE-T1`, `PRIVATE-SISYPHUS-EVIDENCE-T3`,
  `PRIVATE-SISYPHUS-EVIDENCE-T5`, `PRIVATE-SISYPHUS-EVIDENCE-T6`,
  `PRIVATE-SISYPHUS-EVIDENCE-T9`, and `PRIVATE-SISYPHUS-EVIDENCE-T10` —
  unreviewed hidden execution evidence grouped by task; the inventory withholds
  underlying paths and hashes and classifies these as `PRIVATE_LOCAL`.

For all these IDs, exact private paths, hashes, transcript/session identifiers,
and payloads remain intentionally withheld. Do not copy this evidence into
public documents or the proposed tracking list. The existing
[inventory](inventory.tsv) and [dependency map](dependencies.md) are the safe
provenance locations; they preserve opaque references without exposing raw
content. This differs from public source documents already named in inventory
rows with `LOCAL_ONLY` status: those path-visible documents may be untracked,
but that local state still does not establish release inclusion. Opaque private
evidence is excluded regardless of local existence and is absent from a clean
clone/release tracking.

## Future record-keeping rule for Codex, OpenCode, and OMO

Keep project-useful, verified summaries under `docs/`. Keep active task
workstate in the namespace belonging to the tool currently used. Tool names and
storage location are not the project target; state the target repository
explicitly when it differs.

For each new project record, state its date, scope, status, origin, source hash
when available, evidence level, and supersession relationship. Use bounded,
dated verdicts; retain earlier outcomes instead of silently replacing them.
Preserve dated or hash-frozen originals and link to them rather than rewriting
their evidence. Distinguish local presence from tracked inclusion and offline
checks from provider or phone evidence.

Never copy private session transcripts, credentials, ignored raw logs, or
active tool state into public documentation. Do not infer authorship, release
tracking, or repository target from a file's location. An offline PASS must
never imply provider, phone, deployment, or product readiness.

## Limits and owner decisions

Todo 1's exact pre-edit status is irrecoverable and remains `[~]`. The broad
dirty checkout limits attribution; this handoff does not assert that every
dirty path was audited for ownership. Owner review remains required for the
ambiguous sources and modified tracked guides listed above, and for any future
decision about the root excluded response. No deletions are authorized.

The curated checks are local documentation checks only. Link and hash PASS do
not prove a clean checkout, tracking, release inclusion, deployment, live
providers, or phone acceptance. The September 23 report keeps offline PASS,
provider prior FAIL, post-fix provider NOT_RUN, consolidated INCONCLUSIVE, and
22 phone cases NOT_RUN distinct. Markdown LSP is unavailable in this
environment; no tool configuration was changed.
