# Contradictions and owner review

Curated/observed in the current working tree: 2026-09-23. This is the
curation observation date, not a claim about when the architecture/runtime work
or cited source documents were created.

This record separates dated source claims from present working-tree orientation.
The cited documents remain at their original paths. `LOCAL_ONLY` is local
availability, not tracked-release inclusion. No source is silently overwritten.

## Architecture maturity

- **Dated source:** [Architecture README, lines 42-44](../architecture/README.md#boundaries)
  calls the backend a control-plane skeleton, the frontend a non-buildable mockup,
  and the root Pipecat runtime the voice execution owner.
- **Current orientation:** [Project master guide](../project_master_guide.md)
  describes the current working-tree product candidate. Its boundary is React
  through the control plane to the separate Hermes/OpenCall engine; root Pipecat
  is compatibility. See also the [call-engine ADR](../adr/0001-call-engine-boundary.md).
- **Disposition:** The architecture README is already modified in the observed
  worktree, and its authorship/mutability are not established. `REVIEW_OWNER`:
  no edit, archive, move, or deletion. Keep its route and inbound links intact.

## January runtime request contract

- **Frontend PRD:** [Runtime request, lines 632-647](../../frontend/BACKEND_LAYER_MVP_PRD.md#a4-runtimes-docker)
  specifies caller-provided `image` and `env`, including a public domain and
  Supabase service-role key.
- **Backend PRD:** [Runtime request, lines 632-645](../../backend/docs/BACKEND_LAYER_MVP_PRD.md#a4-runtimes-docker)
  states that image and environment are server-owned settings, rejects public
  image/environment and unknown fields, and shows `{}` as the request body.
- **Preferred current boundary:** [Backend README runtime topology](../../backend/README.md#runtime-topology)
  describes server-owned `RUNTIME_IMAGE` and `RUNTIME_ENVIRONMENT`; the
  [project guide](../project_master_guide.md) is the current product orientation.
- **Disposition:** This is a real contract divergence, not a merged claim. Both
  tracked PRDs stay unchanged at their original paths; no version or authorship
  inference is made here.

## Correlation reports

`frontend/CORRELATION_REPORT.md` SHA-256:
`bff64582e4e456896c3fa13b996fd809fbf351b9685fbc81c4569c8f0115c368`.
`backend/docs/CORRELATION_REPORT.md` SHA-256:
`bff64582e4e456896c3fa13b996fd809fbf351b9685fbc81c4569c8f0115c368`.
The files are byte-identical by exact SHA-256 comparison. They are not edited,
deduplicated, moved, or treated as removal candidates; authorship remains
unresolved in the inventory.

## Review queue and explicit non-actions

- `docs/architecture/README.md` and `docs/guides/README.md`: `REVIEW_OWNER`.
  Neither agent authorship nor mutability is established, so neither was
  rewritten or archived. Existing routes remain in place.
- [September 11 RAIO-X Markdown](../RAIO-X-ESTADO-2026-09-11.md) and
  [HTML](../RAIO-X-PROGRESSO-2026-09-11.html): immutable dated snapshots, not
  current dashboards. Both original byte streams remain unchanged.
- [deep-research-report (3).md](../../deep-research-report%20%283%29.md): the
  first-line evidence classifies it as an unrelated generic future-research
  response, not project research. Its source disposition remains
  `REVIEW_OWNER; leave_unchanged` because origin and release intent are
  unresolved. Separately, its future-removal status is `blocked_by_reference`:
  [dependencies](dependencies.md#public-source-to-target-map) record incoming
  references from `.omo/plans/hermes-phone-calls-tool-data-rich.md` and
  `.omo/plans/agent-documentation-consolidation-20260923.md`. The original
  remains in place and excluded from canonical research navigation. An
  [unchanged local copy](../history/agent-work/excluded/deep-research-report-3.md)
  preserves bytes but does not establish tracked-release inclusion or authorize
  deletion. Any future removal requires owner review and a durable independent
  or approved tracked preservation basis.
- Other dated reports and both runtime PRDs remain at their original paths. No
  dated evidence, HTML, tracked PRD, correlation report, or uncertain guide was
  changed.
