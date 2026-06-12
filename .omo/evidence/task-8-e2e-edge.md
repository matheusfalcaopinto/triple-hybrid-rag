# Task 8 Mocked Dashboard Edge States

- Uploaded a second fixture response and asserted explicit zero-entity extraction: `Entities: 0` and `Entity extraction succeeded: 0 entities`.
- Ran retrieval-only/no-provider Query Explorer response with empty answer text and asserted the `generation not run` answer state.
- Asserted legitimate all-zero score fields render as `0.000` for lexical, semantic, graph, RRF, rerank, and final despite unrelated rerank fallback values of `0.99`/`0.98` in `rerank_scores`.
- Asserted no evidence link states through empty citations/source spans in RAG Studio and `missing evidence`/`explicit no-evidence state` in Claims/Evidence.
- Screenshot: `.sisyphus/evidence/task-8-e2e-edge.png`.
