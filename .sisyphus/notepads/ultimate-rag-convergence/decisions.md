# Decisions

## 2026-04-28 Task: session-start
- Follow plan defaults: modular platform, target-native behavior, no direct Ouroboros source copy, contract-first TDD, and no default-on advanced features without gates.
- Preserve `thr` and `thr-dashboard` entrypoints unless a task-specific migration shim dictates otherwise.


## 2026-04-28 17:07:55 UTC Task 2: core domain contracts
- Kept `SearchResult` unchanged and returned it from store Protocols so richer evidence/citation contracts are additive rather than a retrieval-result migration.
- Made root package heavy exports (`RAG`, core graph/extractor helpers) lazy-loaded in `src/triple_hybrid_rag/__init__.py` so importing lightweight contracts does not require runtime tokenizer/provider dependencies.


## 2026-05-14 Task 0.1: BM25 backend integration choice
- Production BM25 should rebuild the index from the current tokenized corpus on writes/refreshes; the upstream library is effectively read-mostly and does not expose an incremental mutable index API.
- Use a lightweight tokenizer first (`lower()` + whitespace split or regex word split), then layer better tokenization only if retrieval quality demands it.
- Wrap query scoring in async services with a thread offload when called from request handlers to avoid blocking the event loop.
