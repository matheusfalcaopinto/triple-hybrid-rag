# Dated project chronology

This timeline separates dated Git history from later plans, reports, and local
observations. `observed_at` is the date this chronology checked the cited source
in the current working tree. It does not mean the source was committed or that
the event was repeated on that date.

The root `HEAD` is `2961acb`, a Git commit dated 2026-01-16. The August and
September entries below are dated documents or observed local checkpoints, not
implementation commit hashes. No authorship or event date is inferred from file
modification time. The working tree is broadly dirty; this timeline makes no
whole-worktree attribution claim.

| Event date | Date source | Event | observed_at | Evidence tier | Sources and limits |
| --- | --- | --- | --- | --- | --- |
| 2026-01-11 | commit date | Initial voice-agent Pipecat runtime commit (`804be01`), followed the same day by the frontend/backend folders (`1f28e00`). | 2026-09-23 | Git commit history | [Recorded history](../RAIO-X-ESTADO-2026-09-11.md) lists the hashes and sequence; [804be01](../RAIO-X-ESTADO-2026-09-11.md) independently verified with `git show`. |
| 2026-01-12 | commit date | VAD adapter and local stubs (`31899f9`), then Portuguese TTS/call repair (`59658ed`) and latency/fire-and-forget/post-call work (`842c575`). | 2026-09-23 | Git commit history | [Recorded history](../RAIO-X-ESTADO-2026-09-11.md). |
| 2026-01-13 | commit date | In commit order, the RAG plan/architecture documentation commit (`c6243ab`) came first, followed by the RAG implementation with `halfvec(4000)` (`9d11585`). | 2026-09-23 | Git commit history | [Recorded history](../RAIO-X-ESTADO-2026-09-11.md). |
| 2026-01-14 to 2026-01-16 | commit date | In commit order: triple-hybrid retrieval (`991baf9`, Jan 14), RAG2 missing components (`e9fa790`, Jan 14), RAG2 100%-complete (`eda2e1f`, Jan 15), then root `HEAD` `2961acb` (Jan 16), titled “Initial commit: Triple Hybrid RAG implementation.” These are all Git commits. | 2026-09-23 | Git commit history | [Recorded history](../RAIO-X-ESTADO-2026-09-11.md); [991baf9](../RAIO-X-ESTADO-2026-09-11.md) independently verified with `git show`. |
| 2026-05-06 | document date | The RAG-removal plan records intent to remove the in-repository RAG implementations and keep a non-RAG knowledge seam. Its notepad records dated RAG-removal work findings. These are historical workstream records, not current activity. | 2026-09-23 | Dated plan and agent work-state record | [RAG-removal plan](../../.sisyphus/plans/rag-removal-stabilization.md); [dated findings](../../.omo/notepads/rag-removal-stabilization/learnings.md). |
| 2026-05-28 to 2026-05-29 | document date | Hermes phone-call and Pipecat planning notes identify `../hermes-call-engine` as the implementation target. The planning artifacts are stored here; their target is not this repository. May boulder timestamps are bounded historical work-state observations only, not September activity. | 2026-09-23 | Dated plan and agent work-state record | [Hermes phone-call plan](../../.omo/plans/hermes-phone-calls-tool.md); [Pipecat plan](../../.omo/plans/hermes-pipecat-conversation-agent.md); [dated work-start notes](../../.omo/notepads/hermes-pipecat-conversation-agent/learnings.md). |
| 2026-08-24 | document date | The ADR records the P0/P1 boundary: React product surface through the control plane to a separately deployed OpenCall engine, with root Pipecat retained as compatibility. This is an architectural decision, not evidence of deployment or certification. | 2026-09-23 | Dated decision record | [ADR 0001](../adr/0001-call-engine-boundary.md). This date is not the date of `2961acb`. |
| 2026-09-05 | document date | A product-gap checkpoint reports bounded local repairs and verification, while stating that the broader project goal remains active and this is not production certification. | 2026-09-23 | Dated local verification and review | [Product-gap closure checkpoint](../development/PRODUCT_GAP_CLOSURE_2026-09-05.md). |
| 2026-09-07 to 2026-09-11 | document date | Dated closeout and follow-up records describe subsequent local repairs and bounded reviews. Whole-project REQUEST CHANGES / production-block boundaries remain; these entries do not establish release or live-service readiness. | 2026-09-23 | Dated review and local verification | [September 7 closeout](../certification/repository-closeout-review-2026-09-07.md); [September 11 follow-up](../certification/current-state-follow-up-2026-09-11.md); [September 11 snapshot](../RAIO-X-ESTADO-2026-09-11.md). |
| 2026-09-22 | document date | The user scope correction narrows the voice-validation goal to voice-pipeline elements, not backend/frontend/OpenCall module integration. A separate gap report documents requirements and blockers, not a functional or telephone run. | 2026-09-23 | Dated scope record and inspection report | [Voice-pipeline scope](../testing/voice-pipeline-scope.md); [integration-gap report](../testing/reports/2026-09-22-call-suite-integration-gaps.md). |
| 2026-09-23 | document date | The v4 report records offline run 03 as PASS for its local scope. Provider round 02 remains FAIL, the post-fix provider layer is NOT_RUN, the consolidated result is INCONCLUSIVE, and all phone cases remain NOT_RUN. No provider rerun or phone call is claimed. | 2026-09-23 | Dated offline test report | [v4 implementation report](../testing/reports/2026-09-23-call-suite-v4-implementation.md). Phone acceptance: `NOT_RUN`. |

## Reading the chronology

- Navegação por período: [maio, RAG e Hermes](workstreams/2026-05-rag-hermes.md),
  [agosto/setembro, reparos do produto](workstreams/2026-08-09-product.md) e
  [setembro, validação de voz](workstreams/2026-09-voice-validation.md).
  Para divergências e arquivo, veja [contradições](contradictions.md) e
  [cópias históricas](../history/agent-work/README.md). Cada registro aponta
  para suas fontes originais; nenhum link implica inclusão em release.
- Git commit dates above come from `git log --reverse --date=short` and were
  spot-checked with `git show --no-patch`; a report's mention of a hash does not
  convert later working-tree changes into commits.
- Document dates identify the dated content of a plan, ADR, report, or notes.
  They are not commit dates.
- `observed_at` identifies this local source check on 2026-09-23. Local presence
  does not establish tracked-release inclusion.
- Evidence tiers remain distinct. In particular, offline PASS is not provider
  PASS, telephone acceptance, production approval, or whole-project certification.
