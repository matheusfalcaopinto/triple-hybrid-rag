# Incoming references and frozen evidence (Task 2, 2026-09-23)

This map describes the **current working tree**, not a tracked release. It consumes the 42-row, ten-column [inventory](inventory.tsv) without changing it. `LOCAL_ONLY` means present here but not established as included in a clean checkout: the selected plans, reports and validation documents below are untracked; the raw log tree is ignored. A link resolving on this disk is not proof of release inclusion or a passing call. Task 2 relocated or rewrote no original candidate. Todo 1's unavailable pre-edit snapshot remains unavailable; this map does not cure that gap.

Classification: `runtime-linked` is referenced by executable suite code; `hash-frozen` is a manifest or receipt whose original bytes must remain at its cited path; `historical-reference` is a dated document or plan link; `private-local-evidence` is an opaque pointer to unreviewed local evidence. A cited missing file is `LOCAL_ONLY_MISSING`, not a replacement request. All entries below have disposition `leave_in_place`; inventory rows marked `REVIEW_OWNER; leave_unchanged` retain that stricter authorship decision. No removal or move is authorized merely by a zero-link result.

## Public source to target map

| Incoming source | Existing target or target group | Class and hold |
| --- | --- | --- |
| `src/voice_agent/call_validation/runner.py:1102`; `docs/testing/call-suite-v4-implementation.md:5`; `docs/testing/reports/2026-09-23-call-suite-v4-implementation.md:153` | `docs/testing/agent-validation-suite-v4.yaml` | `runtime-linked`; versioned manifest, `leave_in_place` |
| `src/voice_agent/call_validation/manifest.py:418`; `docs/testing/README.md:9`; `docs/testing/call-suite-v4-implementation.md:4`; dated September 22/23 reports | `docs/testing/manual-call-suite-v4.md` | `runtime-linked`; manual suite, `leave_in_place` |
| `src/voice_agent/call_validation/manifest.py:419`; `docs/testing/README.md:11`; `docs/testing/manual-call-suite-v4.md:3,116`; `docs/testing/reports/2026-09-23-call-suite-v4-implementation.md:5` | `docs/testing/reports/2026-09-22-call-suite-integration-gaps.md` | `runtime-linked`; dated gap report, `leave_in_place` |
| `docs/testing/README.md:27`; `docs/testing/manual-call-suite-v3.md:3` | `.omx/plans/live-call-validation-20260921.md` and `docs/testing/agent-validation-suite-v2.yaml` | `historical-reference`; v2 remains historical, both `leave_in_place` |
| `.omx/plans/call-suite-v4-implementation-20260923.md:5-6,72`; `docs/testing/reports/2026-09-23-call-suite-v4-implementation.md:3-5` | v4 manual suite, dated gap report, `docs/testing/call-suite-v4-implementation.md` and the September 23 report | `historical-reference`; implementation chain, all `leave_in_place` |
| `.omx/ultragoal/brief.md:4`; `.omx/plans/finish-project-20260905.md:9`; `docs/RAIO-X-ESTADO-2026-09-11.md:75,294` | `.omx/plans/voice-agent-v5-p0-p1-p2-plan.md` | `historical-reference`; `leave_in_place` |
| `.omx/plans/voice-agent-v5-p0-p1-p2-plan.md:100`; `.omx/plans/prd-simulator-durability-20260907.md:105`; `.omx/plans/prd-s2-handoff-idempotency-20260911.md:24`; `docs/development/PRODUCT_GAP_CLOSURE_2026-09-05.md:94`; `docs/certification/repository-closeout-review-2026-09-07.md:134`; `docs/RAIO-X-ESTADO-2026-09-11.md:77,296` | `.omx/plans/finish-project-20260905.md` | `historical-reference`; many further scoped plan/context references, `leave_in_place` |
| `docs/RAIO-X-ESTADO-2026-09-11.md:73,295`; `.omo/plans/agent-documentation-consolidation-20260923.md:104,129` | `.omx/ultragoal/brief.md` | `historical-reference`; `leave_in_place` |
| `.omx/plans/finish-project-20260905.md:570`; `.omx/context/c09b-plan-review-20260908.md:5`; `docs/certification/cli-tool-boundary-2026-09-08.md:109`; `docs/RAIO-X-ESTADO-2026-09-11.md:84,299` | `.omx/plans/c09b-cli-execution-20260908.md` and `.omx/context/c09b-cli-execution-20260908.md` (two distinct records) | `historical-reference`; keep the plan and execution context separately at their existing paths |
| `.omx/context/c09b-verification-r1-20260911.md:9`; `.omx/context/c09b-final-review-r1-20260911.md:4`; `docs/certification/cli-tool-boundary-2026-09-08.md:31` | `.omx/context/c09b-review-r1-20260911.sha256` | `hash-frozen`; `leave_in_place` |
| `docs/certification/simulation-voice-authorization-2026-09-12.md:144-147` | `.omx/context/simulation-voice-review-r2-20260912.sha256` | `hash-frozen`; `leave_in_place` |
| `docs/development/PRODUCT_GAP_CLOSURE_2026-09-05.md:53` | `.omx/plans/product-gap-freeze-20260905.sha256` | `hash-frozen`; `leave_in_place` |
| `.sisyphus/plans/rag-removal-stabilization.md:135,142`; `.omo/plans/rag-removal-stabilization.md:135,142` | `.sisyphus/evidence/task-1-rag-removal-manifest.txt` | `hash-frozen`; public checklist summary, `leave_in_place`; other unreviewed evidence is opaque below |
| `.omo/plans/rag-removal-stabilization.md`; the historical RAG work record | `.omo/evidence/task-1-rag-removal-manifest.txt` | `hash-frozen`; separately stored identical public summary, `leave_in_place` |
| `.omo/plans/hermes-phone-calls-tool-data-rich.md:20`; `.omo/notepads/hermes-pipecat-conversation-agent/learnings.md:5`; `.omo/plans/agent-documentation-consolidation-20260923.md:68,104,120` | `.omo/plans/hermes-phone-calls-tool.md` and `.omo/plans/hermes-pipecat-conversation-agent.md` | `historical-reference`; Hermes-targeted records stored in this checkout, `leave_in_place` |
| `docs/RAIO-X-ESTADO-2026-09-11.md:18,309`; `.omo/plans/agent-documentation-consolidation-20260923.md:122` | `.sisyphus/plans/rag-removal-stabilization.md` | `historical-reference`; `leave_in_place` |
| `docs/RAIO-X-PROGRESSO-2026-09-11.html:641`; `.omo/plans/agent-documentation-consolidation-20260923.md:86,149` | dated RAIO-X Markdown/HTML pair | `historical-reference`; frozen dated snapshots, `REVIEW_OWNER; leave_unchanged` |
| `.omo/plans/hermes-phone-calls-tool-data-rich.md:15`; `.omo/plans/agent-documentation-consolidation-20260923.md:147,149` | `deep-research-report (3).md` | `historical-reference`; an incoming name/reference exists and authorship is uncertain: `REVIEW_OWNER; leave_unchanged`, no removal |

The consolidation plan itself cites additional inventory candidates (dated certification, development and testing reports, older PRDs and duplicate correlation reports). Those references are not proof of ownership or permission to archive. Keep all original inventory paths at `leave_in_place` for this task, including candidates whose incoming-link search found no literal link; `REVIEW_OWNER` retains `leave_unchanged`. The root `README.md`, project guide and architecture guide also retain their existing inbound links and their original dirty-tree state. This is not a zero-inbound clearance for a future move: any proposed archive requires a fresh complete inbound scan, author review and a durable independent backup.

## Opaque local evidence and missing references

| Incoming source | Link name / local availability | Class and hold |
| --- | --- | --- |
| `docs/testing/reports/2026-09-23-call-suite-v4-implementation.md:65-100` | `PRIVATE-LOGS-OMX`: implementation evidence directory plus run-01/run-02/run-03 reports, run-02 diagnosis, three JUnits, composed result, four lint/typecheck outputs, offline summary and redaction check. Directory and all 14 listed files exist locally; ignored, not release-included. | `private-local-evidence`; names only, no payload or hash read; `leave_in_place` |
| `docs/testing/reports/2026-09-23-call-suite-v4-implementation.md:148`; `.omo/plans/agent-documentation-consolidation-20260923.md:140` | `PRIVATE-LOGS-OMX`: generated participant card and an additional cited verification summary, both locally present. | `private-local-evidence`; ignored `LOCAL_ONLY`; `leave_in_place` |
| `.sisyphus/plans/rag-removal-stabilization.md` | `PRIVATE-SISYPHUS-EVIDENCE-T1/T3/T5/T6/T9/T10`: two linked artifacts per group present locally, untracked except one ignored artifact. The public checklist summary is counted separately above. | `private-local-evidence`; `PRIVATE_LOCAL`, `leave_in_place` |
| `.sisyphus/plans/rag-removal-stabilization.md` | Task groups 2, 4, 7 and 8 cite nine absent artifacts (2/2/2/3). | `private-local-evidence`; `LOCAL_ONLY_MISSING`, `leave_in_place`; no substitute inferred |
| `.omo/plans/hermes-pipecat-conversation-agent.md`; `.omo/plans/hermes-phone-calls-tool.md`; `.omo/plans/hermes-phone-calls-tool-data-rich.md` | Their literal evidence-link sets have respectively 24/24/26 unique names, with 8/23/26 present and 16/1/0 missing on this disk. These counts do not imply execution completeness. | `private-local-evidence`; absent links `LOCAL_ONLY_MISSING`; present links `PRIVATE_LOCAL`, `leave_in_place` |

The exact deliberate negative probe `../../.omo/evidence/__deliberately_missing_task2_probe__.md` from `docs/testing/README.md` resolves under the local evidence namespace but is **absent**, labeled `LOCAL_ONLY_MISSING`; it is a QA input, not an incoming link authored in that README. Public paths and digests of private payloads are intentionally withheld. Raw logs, unreviewed evidence and external transcripts were not opened.

## Selected public-byte pins

The selected *public* cited files were SHA-256 checked before any transformation (none occurred):

| Public path | SHA-256 |
| --- | --- |
| `.omx/context/c09b-review-r1-20260911.sha256` | `3a9fd3b1e2b6c9d83a43bfe6fbee476299d5ba8014453a334ec34166c8bdbe4a` |
| `.omx/context/simulation-voice-review-r2-20260912.sha256` | `f4a08ff7637a34dd3c9338ffc2c0789510f9f2263e739ce2ffac40fdb53a6ccd` |
| `.omx/plans/product-gap-freeze-20260905.sha256` | `4256536eacc3170c2168e2f0c6fbeeb626ac2b9e232e2a47273e35f5d7a8c24c` |
| `.sisyphus/evidence/task-1-rag-removal-manifest.txt` and `.omo/evidence/task-1-rag-removal-manifest.txt` (each) | `0679885fed4970f80759d66da9f319d453ac1f39ae3100bd259945f2368e1f44` |
| `docs/testing/agent-validation-suite-v4.yaml` | `ef9a003a765d59b5c424da4294854a6d76a992a76896097332c617bb255b967f` |
| `docs/testing/manual-call-suite-v4.md` | `1886dee8623139bc754843780a2f98478b6444ea7e015eba4a9406f441a5d16b` |
| `docs/testing/reports/2026-09-22-call-suite-integration-gaps.md` | `0e4f3d8e1e94a64e40da4b7d4cb11deb87e267a13498afc7d56d7bfc990b95c2` |

Each listed file is present but untracked (`??`) on the scoped Git check and thus `LOCAL_ONLY` pending an independently authorized tracking choice. These byte pins are observations on this working tree, not verified release artifacts. A separate inventory check found 32/33 public digests matching: the consolidation plan's current digest differs from its inventory value. Its change time or authorship is not inferred; hold it in place and reconcile its provenance separately rather than silently updating the inventory. The protected Task 2 receipt records the path-resolution commands, status scope and before/after sample checks; it is not intended for publication.
