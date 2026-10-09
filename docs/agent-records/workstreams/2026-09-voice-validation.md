# Validation-suite revisions and outcomes

This is a dated source map for the voice-pipeline validation suite in the
`voice-agent-v5` working tree. Dates below are source/document dates, not Git
implementation dates. A local link does not establish inclusion in a tracked
release. The [testing README](../../testing/README.md) is `LOCAL_ONLY` in this
checkout and remains the entry point for its historical results and limits.

## Transition map

| Order | Source/document date | Transition | Record and bounded meaning |
| --- | --- | --- | --- |
| 1 | 2026-09-22 | User scope correction | The [scope contract](../../testing/voice-pipeline-scope.md) narrows the goal to elements and integrations within the voice-agent pipeline, excluding inter-module product integration such as OpenCall, backend, and frontend. It supersedes the cross-module gates in v2. |
| 2 | 2026-09-21, as recorded in the v1/v2 source documents | v1 to v2 lineage | The [v1 manifest](../../testing/live-call-suite-v1.yaml) records a five-call design and supersession by v2. The [v2 manifest](../../testing/agent-validation-suite-v2.yaml) and [v2 plan](../../../.omx/plans/live-call-validation-20260921.md) organize autonomous phases and three final calls. The v2 YAML is declarative and was not consumed by the existing runners; its product/control-plane/OpenCall gates are now historical, not requirements of the corrected pipeline scope. |
| 3 | 2026-09-22 | v3 manual revision | The [v3 manual suite](../../testing/manual-call-suite-v3.md) replaces v2's phone stage with V1/V2/V3 and proposes the then-conditional cases. It is planning, not evidence that calls were run. |
| 4 | 2026-09-22 | Gap diagnosis | The [dated gap report](../../testing/reports/2026-09-22-call-suite-integration-gaps.md) documents nine pipeline/test-support gaps, distinguishes missing function from missing adaptation and missing phone proof, and concludes the full round was not ready. It records no new functional tests or calls in that review. |
| 5 | 2026-09-23 | v4 implementation and reported results | The [v4 manual suite](../../testing/manual-call-suite-v4.md) makes the previously conditional wait, DTMF, silent B, and tool-chain requirements mandatory for complete acceptance. The [implementation plan](../../../.omx/plans/call-suite-v4-implementation-20260923.md) and [dated report](../../testing/reports/2026-09-23-call-suite-v4-implementation.md) describe local implementation and separately scoped results below. This date is the source/report date, not a Git implementation date. |

### Preserved v4 outcomes

Each line is a separate scope and points to its dated source. These values are
not aggregated across rounds, and the offline test total is not a provider or
phone result.

| Scope | Result | Dated source |
| --- | --- | --- |
| Offline v4 run 03 | **342 distinct tests PASS** for the offline scope. The report separately lists three composed flow scenarios as PASS; do not add those to the 342 distinct tests. | [September 23 report, offline verification](../../testing/reports/2026-09-23-call-suite-v4-implementation.md#verifica%C3%A7%C3%A3o-final-depois-das-corre%C3%A7%C3%B5es) |
| Provider round 02, before the fix | **FAIL**. The real-provider path did not produce the response after the tool; sixteen other provider scenarios were NOT_RUN. | [September 23 report, preserved round 02 result](../../testing/reports/2026-09-23-call-suite-v4-implementation.md#evid%C3%AAncia-hist%C3%B3rica-preservada) |
| Post-fix provider layer | **NOT_RUN**. No provider rerun occurred after the offline correction. The earlier provider failure remains in the record. | [September 23 report, gate comparison and interpretation](../../testing/reports/2026-09-23-call-suite-v4-implementation.md#verifica%C3%A7%C3%A3o-final-depois-das-corre%C3%A7%C3%B5es) |
| Consolidated v4 result | **INCONCLUSIVE**, with local layers passing but the provider layer NOT_RUN. `READY_FOR_CALLS=false` and `complete=false`. | [September 23 report, consolidated result](../../testing/reports/2026-09-23-call-suite-v4-implementation.md#verifica%C3%A7%C3%A3o-final-depois-das-corre%C3%A7%C3%B5es) |
| Telephone cases | **All 22 cases NOT_RUN**. No acoustic approval artifact exists for any case. | [September 23 report, phone case table](../../testing/reports/2026-09-23-call-suite-v4-implementation.md#verifica%C3%A7%C3%A3o-final-depois-das-corre%C3%A7%C3%B5es) |

Offline tests or suite implementation do not certify provider audio, a phone
call, media, production, or the whole product. In particular, `342 PASS` alone
cannot imply provider or telephone readiness: the report explicitly retains
provider round 02 as FAIL, the post-fix provider layer as NOT_RUN, the aggregate
as INCONCLUSIVE, and all 22 phone cases as NOT_RUN, with
`READY_FOR_CALLS=false`.

## Artifact disposition and local evidence

The [v4 suite manifest](../../testing/agent-validation-suite-v4.yaml),
[v4 manual suite](../../testing/manual-call-suite-v4.md), and [September 22 gap
report](../../testing/reports/2026-09-22-call-suite-integration-gaps.md) remain
at their active paths, unchanged. The runtime validation code consumes or
references this trio, so this workstream only maps them and does not move or
rewrite them.

The [.omx/logs verification summary](../../../.omx/logs/call-suite-v4-implementation-20260923/verification-summary.json)
is `LOCAL_ONLY`: its path is cited by the plan, but this record does not assert
tracked-release inclusion and its payload was not read. The public plan and
September 23 report provide the described outcome; the raw summary is not
needed to interpret it.
