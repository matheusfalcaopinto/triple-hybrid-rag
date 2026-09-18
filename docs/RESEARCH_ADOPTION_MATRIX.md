# Triple-Hybrid RAG — Complete Feature Adoption Matrix

Consolidated from 9 research sources: triple-hybrid-rag self-analysis, Ouroboros, MiroFish, MiroFish-1, embed-rerank-ocr-server, voice-agent-v5, karpathy-knowledge, Eigent, ProjectOracle.

**Date:** 2026-05-13

---

## Research Sources

| Repository | Path | Type | Key Contribution |
|---|---|---|---|
| triple-hybrid-rag | `/mnt/nvme1tb/repos/triple-hybrid-rag` | Self-analysis | Baseline capabilities, partial/scaffold inventory |
| Ouroboros | `/mnt/nvme1tb/repos/ouroboros` | Local-first autonomous KB | Retrieval strategies, orchestration loop, vault rendering, model setup |
| MiroFish | `/mnt/nvme1tb/repos/MiroFish` | Multi-agent swarm prediction | Agent orchestration, report tools, D3 viz, OASIS simulation |
| MiroFish-1 | `/mnt/nvme1tb/repos/MiroFish-1` | Fork of MiroFish | Sentiment analysis, bilingual UI, same core pipeline |
| embed-rerank-ocr-server | `/mnt/nvme1tb/repos/embed-rerank-ocr-server` | GPU inference service | Batch embeddings, multimodal models, model variant swapping |
| voice-agent-v5 | `/mnt/nvme1tb/repos/voice-agent-v5` | Ancestor of triple-hybrid | 63 MCP tools, Docker runtime mgmt, Prometheus metrics |
| karpathy-knowledge | `/mnt/nvme1tb/repos/karpathy-knowledge` | Documentation only | Wiki pattern, index/log pattern, selective forgetting |
| Eigent | `/mnt/nvme1tb/repos/eigent` | Desktop agent workforce | Multi-agent workforce, MCP tools, flow editor, human-in-loop |
| ProjectOracle | `/mnt/nvme1tb/repos/ProjectOracle` | Predictive intelligence engine | Contestation/voting, quantitative layer, 36-tool system, media pipeline |

---

## Legend

| Symbol | Status in triple-hybrid-rag |
|---|---|
| ✅ **DONE** | Fully implemented, enabled by default, tested |
| ⚠️ **PARTIAL** | Code exists but incomplete, has known gaps |
| 🔧 **SCAFFOLD** | Contract/adapter/skeleton exists, not production-ready |
| 🚫 **GATED** | Implemented but disabled-by-default / behind capability registry / behind eval gates |
| ❌ **ABSENT** | No implementation exists |

---

## 1. Retrieval & Search

| # | Feature | Status | Source(s) | Details |
|---|---|---|---|---|
| 1 | **Lexical retrieval (Postgres FTS)** | ✅ DONE | — | `tsvector`/`tsquery`, GIN index, weighted ranking |
| 2 | **Semantic retrieval (pgvector HNSW)** | ✅ DONE | — | Configurable dimension, Matryoshka truncation 2048→1024 |
| 3 | **Graph retrieval (SQL CTE)** | ✅ DONE | — | Recursive CTE traversal, entity/relation/mention tables |
| 4 | **RRF fusion** | ✅ DONE | — | Configurable weights: graph=1.0, semantic=0.8, lexical=0.7 |
| 5 | **BM25 lexical backend** | 🔧 SCAFFOLD | Ouroboros | `BM25LexicalStore` in `retrieval/stores.py` — explicitly labeled "Experimental BM25 scaffold that stays disabled until eval gates pass." Ouroboros has `BM25Channel` using `rank-bm25`, production-ready. |
| 6 | **Adaptive fusion** | 🚫 GATED | Ouroboros | `retrieval/adaptive_fusion.py` exists but EXPERIMENTAL. Ouroboros has `AdaptiveFusion` with score-aware weighting beyond static RRF — cleaner contract pattern. |
| 7 | **Adaptive query routing** | 🚫 GATED | Ouroboros | `retrieval/query_router.py` (794 lines) with `QueryCategory`, `RetrievalStrategy` enums. Missing: dynamic query feature extraction layer (`query_features.py` — token count, entity density, NL heuristics) that Ouroboros has. |
| 8 | **Query expansion** | 🚫 GATED | Ouroboros | `retrieval/query_expansion.py` — implemented but EXPERIMENTAL. Ouroboros combines sub-query generation + HyDE in one structured LLM call. |
| 9 | **HyDE query transformation** | 🚫 GATED | Ouroboros | `retrieval/hyde.py` (579 lines) — implemented but EXPERIMENTAL. Ouroboros bundles it with query expansion for efficiency. |
| 10 | **SPLADE sparse retrieval** | 🚫 GATED | — | `retrieval/splade.py` (647 lines) — implemented but capability-registry-gated, no config flag. |
| 11 | **Multi-stage reranking** | 🚫 GATED | Ouroboros | `retrieval/multi_stage_rerank.py` (480 lines) — 4 stages implemented but EXPERIMENTAL. Ouroboros has `StagedReranker` with pluggable `RerankStage` contracts — cleaner pattern. |
| 12 | **Staged reranking contracts** | ⚠️ PARTIAL | Ouroboros | Stages hardcoded in `RerankerConfig`. Ouroboros uses `RerankStage` Protocol for pluggability. |
| 13 | **Self-RAG reflection** | 🚫 GATED | Ouroboros | `retrieval/self_rag.py` (588 lines) — implemented, capability-registry-gated. Ouroboros has `SelfRAGStrategy` as pluggable class. |
| 14 | **Corrective RAG** | 🚫 GATED | Ouroboros | `retrieval/corrective_rag.py` (584 lines) — implemented, gated. Web search integration is optional. Ouroboros has `CorrectiveRAGStrategy`. |
| 15 | **Agentic RAG** | 🚫 GATED | Ouroboros, ProjectOracle | `retrieval/agentic_rag.py` (613 lines) — implemented, gated. Missing: LangGraph checkpointing, structured tool registry like Ouroboros's `RuntimeAgent` or ProjectOracle's 36-tool system. |
| 16 | **Diversity optimization (MMR/DPP)** | 🚫 GATED | — | `retrieval/diversity.py` (428 lines) — implemented but pipeline-builder-gated. |
| 17 | **Context compression** | 🚫 GATED | Eigent | `retrieval/context_compression.py` — implemented, pipeline-gated. Eigent's roadmap includes context compression as a target. |
| 18 | **Batch retrieval processing** | 🚫 GATED | — | `retrieval/batch.py` — implemented. |
| 19 | **Retrieval caching** | ⚠️ PARTIAL | Ouroboros | L1 in-memory cache works. L2 (Redis/persistent) is `return None` / `pass` placeholder in `retrieval/caching.py:471-479`. Ouroboros has full `QueryCache` with TTL. |
| 20 | **Observability in retrieval** | 🚫 GATED | — | `retrieval/observability.py` — implemented. |
| 21 | **Context packing** | ✅ DONE | — | `retrieval/context_packing.py` — citations, provenance. |
| 22 | **Hierarchical retrieval** | ✅ DONE | — | `retrieval/hierarchical.py` — parent/child expansion. |

---

## 2. Ingestion & Document Processing

| # | Feature | Status | Source(s) | Details |
|---|---|---|---|---|
| 23 | **Hierarchical parent/child chunking** | ✅ DONE | — | Parent 800 tokens, child 200 tokens, overlap 50. |
| 24 | **Semantic boundary planning** | 🚫 GATED | — | `core/semantic_boundary_planner.py` — implemented but `RAG_SEMANTIC_CHUNKING_ENABLED=false` (opt-in). |
| 25 | **Document receipts + idempotency** | ✅ DONE | — | SHA-256 hashing, upsert semantics. |
| 26 | **OCR (Gundam tiling)** | ✅ DONE | — | `rag_ocr_enabled=True` (default), Local Visual RAG API. |
| 27 | **OCR backend switching** | ⚠️ PARTIAL | embed-rerank-ocr-server | Only Local VRAG OCR used. embed-rerank-ocr-server offers LightOnOCR, Nemotron OCR v2 multilingual, GLM-OCR — with speed modes and Docker worker isolation. |
| 28 | **Multimodal embeddings** | 🚫 GATED | embed-rerank-ocr-server | `rag_multimodal_embedding_enabled=False` by default; the opt-in path uses OCR-first text rather than native image embeddings. Nemotron VL models support image+text combined embeddings — could unlock true multimodal retrieval. |
| 29 | **Batch embeddings** | ⚠️ PARTIAL | embed-rerank-ocr-server | Config exists (`rag_embed_batch_size=200`, `rag_embed_concurrent_batches=8`) but likely calls single-chunk endpoint. embed-rerank-ocr-server has `POST /v1/embeddings/batch` — switching endpoint is a config fix, not new code. |
| 30 | **Embedding cache** | ✅ DONE | — | L1 in-memory. L2 Redis placeholder. |
| 31 | **Matryoshka embedding truncation** | ✅ DONE | — | 2048→1024, configurable. |
| 32 | **Pipelined ingestion** | ✅ DONE | — | Overlapping stages, configurable queue size. |
| 33 | **Retry logic (tenacity)** | ✅ DONE | — | 3 attempts, exponential backoff for embed + DB. |
| 34 | **3-tier deduplication** | ⚠️ PARTIAL | ProjectOracle | SHA-256 (tier 1) exists. Missing: MinHash LSH (tier 2, catches rewrites/syndication) and pgvector cosine similarity (tier 3, catches different articles about same event). ProjectOracle implements all 3 tiers. |
| 35 | **OCR quality validation** | ❌ ABSENT | voice-agent-v5 | voice-agent-v5 had confidence scoring, table alignment checks, retry/fallback. Not present in triple-hybrid-rag. |
| 36 | **Table-aware ingestion** | ❌ ABSENT | voice-agent-v5 | voice-agent-v5 preserved tables with "table_context" summary. Not in triple-hybrid-rag. |
| 37 | **Code-aware ingestion** | 🔧 SCAFFOLD | — | Full scanner, AST chunker, blast radius, code graph, wiki export — all scaffold, `SCAFFOLD_ONLY`, disabled by default. |
| 38 | **Obsidian vault ingestion** | ✅ DONE | Ouroboros | `rag_obsidian_*` config — implemented. Ouroboros does the reverse (emits vault). |
| 39 | **Feed ingestion (RSS/GDELT)** | ❌ ABSENT | ProjectOracle | ProjectOracle has `media/news/` with GDELT polling, `fastfeedparser` + `trafilatura` extraction, Federal Register API. |
| 40 | **PDF rendering with OCR fallback** | ⚠️ PARTIAL | Ouroboros | OCR triggers on low-text pages. Ouroboros has fine-grained per-page OCR triggering (char count <20 or non-alpha ratio >0.8). triple-hybrid's threshold is coarser. |

---

## 3. Graph & Knowledge Representation

| # | Feature | Status | Source(s) | Details |
|---|---|---|---|---|
| 41 | **Postgres SQL graph store** | ✅ DONE | — | Default graph backend. Recursive CTE, entity/relation/mention tables. |
| 42 | **PuppyGraph client** | 🔧 SCAFFOLD | — | `graph/puppygraph.py` (508 lines) — Bolt/Cypher client, not the default. |
| 43 | **Neo4j adapter** | 🔧 SCAFFOLD | — | Config fields exist, not wired. |
| 44 | **TigerGraph integration** | ❌ ABSENT | ProjectOracle | ProjectOracle has `graph/client.py` (445 lines) — async REST API with vertex/edge CRUD, GSQL execution, authentication, retries. 5-layer MultiGraph architecture. |
| 45 | **Graph write serialization** | ❌ ABSENT | Ouroboros | Ouroboros has single-writer async queue for graph mutations. triple-hybrid has no write serialization. |
| 46 | **Per-triple provenance** | ⚠️ PARTIAL | Ouroboros | Provenance exists for documents/chunks but not per-graph-triple (source, confidence, extraction method). Ouroboros has `ProvenanceStore` for this. |
| 47 | **SQL fallback adapter** | ✅ DONE | Ouroboros | `graph/sql_fallback.py` exists. Ouroboros has `SQLFallbackGraphAdapter` as explicit interface — cleaner pattern. |
| 48 | **NetworkX traversals** | ❌ ABSENT | Ouroboros | Ouroboros uses NetworkX for cycle-safe simple-path parity. triple-hybrid uses recursive CTE only. |
| 49 | **Entity extraction (NER + relations)** | ✅ DONE | — | LLM-based, configurable entity types, canonical name dedup. |
| 50 | **Ontology suggestions** | ✅ DONE | MiroFish | Durable, tenant-scoped, pending-by-default `rag_ontology_suggestions`. MiroFish has `ontology_generator.py` — LLM-generated schema with strict entity rules and JSON repair. |
| 51 | **Fact promotion pipeline** | 🚫 GATED | — | `graph/fact_promotion.py` — capability-registry-gated. |
| 52 | **Contested graph with blind voting** | ⚠️ PARTIAL | ProjectOracle | `claim_chains` supports `contradicts`/`supersedes`/`invalidates`. Missing: structured voting protocol. ProjectOracle has `voting.py` (298 lines) — blind voting with source weights, supermajority, time-weighted evidence. |
| 53 | **Cascade re-evaluation** | ❌ ABSENT | ProjectOracle | ProjectOracle has `cascade_reeval.py` (236 lines) — dependency graph traversal, confidence decay per hop. No equivalent in triple-hybrid. |
| 54 | **Bi-temporal facts** | ❌ ABSENT | ProjectOracle | Every fact with `t_valid` (real-world time) + `t_learned` (discovery time). triple-hybrid has single timestamp per fact. |
| 55 | **Temporal decay by information type** | ❌ ABSENT | ProjectOracle | Breaking news ~5h half-life, market data ~24h, policy ~1 week, structural ~1 year. No decay mechanism in triple-hybrid. |
| 56 | **Event-sourced graph** | ❌ ABSENT | ProjectOracle | Append-only: FACT_ADDED → CONTESTED → OVERRIDDEN → EXPIRED → PINNED. Never deleted. triple-hybrid's graph mutations are direct writes. |
| 57 | **Contradiction detection** | ❌ ABSENT | Ouroboros | Ouroboros has `contestation/service.py` — active detection during extraction. triple-hybrid has no active detection. |
| 58 | **Claim chains** | ✅ DONE | — | `supersedes`, `contradicts`, `invalidates` links, lifecycle statuses, `thr stale-claims`. |
| 59 | **Investigation queue** | ❌ ABSENT | Ouroboros | Ouroboros has `investigation_queue.py` — persisted follow-up topics with cooldown dedup. No equivalent. |
| 60 | **Importance scoring (TEXXR)** | ❌ ABSENT | ProjectOracle | Multi-signal: Time recency + Entity relevance + Cross-source corroboration + Cross-layer impact + Source credibility. No importance scoring in triple-hybrid. |
| 61 | **Source credibility hierarchy** | ❌ ABSENT | ProjectOracle | 7-tier weights: government_data=1.0, wire_services=0.9, ..., unverified=0.1 with per-topic auto-adjustment. |
| 62 | **5-layer hierarchical graph** | ❌ ABSENT | ProjectOracle | Macro-Economic / Corporate-Market / Geopolitical / Elite Individual / Information-Media with typed cross-layer edges (`causes`, `enables`, `contradicts`, `correlates_with`, `funded_by`, etc.). |
| 63 | **Granger causality edge validation** | ❌ ABSENT | ProjectOracle | Runs continuously to validate/prune temporal edges (p > 0.1 → remove). |

---

## 4. Agent Orchestration & Multi-Agent

| # | Feature | Status | Source(s) | Details |
|---|---|---|---|---|
| 64 | **ReAct agent pattern** | 🚫 GATED | MiroFish | Agentic RAG has basic ReAct. MiroFish's `report_agent.py` (2572 lines) has full tool-calling loop with XML/JSON tool parsing, chat mode. |
| 65 | **LangGraph checkpointing** | ❌ ABSENT | Ouroboros | Ouroboros uses LangGraph with checkpointing for agent state. triple-hybrid's Agentic RAG has no checkpointing. |
| 66 | **Structured tool registry** | ❌ ABSENT | Ouroboros, ProjectOracle | Ouroboros has `RuntimeAgent` with tool registry + `local_search`/`query_graph`/`write_triples` tools. ProjectOracle has 36 tools in 5 categories with per-agent assignment matrix. |
| 67 | **Adversarial synthesis protocol** | ❌ ABSENT | ProjectOracle | PRESENT → CHALLENGE → BRIDGE → SYNTHESIZE. Structured epistemic moves proven to avoid bias amplification. No equivalent. |
| 68 | **Agent bias system with track records** | ❌ ABSENT | ProjectOracle | 2-layer hierarchical weights + auto-computed Brier score adjustments. |
| 69 | **Contrarian agent** | ❌ ABSENT | ProjectOracle | Mandatory devil's advocate, locked weight 1.0, always shown. |
| 70 | **Budget enforcement agent** | ⚠️ PARTIAL | Ouroboros | Static config caps exist (`rag_runtime_max_total_candidates`, etc.). Ouroboros has active `BudgetEnforcer` with JSONL audit snapshots. |
| 71 | **Multi-agent workforce** | ❌ ABSENT | Eigent, MiroFish | Eigent: parallel specialized agents (developer, search, document, multimodal). MiroFish: thousands of OASIS social simulation agents. |
| 72 | **Human-in-the-loop** | ⚠️ PARTIAL | Eigent, ProjectOracle | Review queue exists. Missing: double-threshold auto-routing (auto-approve >0.85, human review 0.30-0.85, auto-reject <0.30) from ProjectOracle. |
| 73 | **Autonomous orchestration loop** | ❌ ABSENT | Ouroboros, ProjectOracle | Ouroboros: `orchestrator/loop.py` (1010 lines) — consume queue → plan → fetch → extract → write → detect gaps → queue follow-ups. ProjectOracle: INGEST → DETECT → INVESTIGATE → PREDICT → CALIBRATE → SLEEP continuous loop. |
| 74 | **Multi-agent social simulation** | ❌ ABSENT | MiroFish | OASIS/CAMEL-based, thousands of agents with independent personalities, parallel Twitter/Reddit. Likely out of scope for RAG. |
| 75 | **Dual-platform parallel execution** | ❌ ABSENT | MiroFish | Twitter + Reddit simultaneous with per-platform logs and memory buffering. |

---

## 5. Quantitative & Analytical Layer

| # | Feature | Status | Source(s) | Details |
|---|---|---|---|---|
| 76 | **Monte Carlo simulation** | ❌ ABSENT | ProjectOracle | 10K+ stochastic paths, probability distributions not point estimates. |
| 77 | **Bayesian networks + do-calculus** | ❌ ABSENT | ProjectOracle | Causal inference, counterfactuals, confounder identification. |
| 78 | **Network centrality + contagion** | ❌ ABSENT | ProjectOracle | Betweenness, eigenvector, PageRank centrality. SIR contagion models. |
| 79 | **Extreme value theory (tail risk)** | ❌ ABSENT | ProjectOracle | Generalized Pareto distribution for black swan events. |
| 80 | **Hidden Markov models (regime detection)** | ❌ ABSENT | ProjectOracle | 3-state model: Bull → Bear → Crisis. |
| 81 | **Information theory metrics** | ❌ ABSENT | ProjectOracle | Shannon entropy, mutual information, KL divergence for agent disagreement. |
| 82 | **Granger causality + VAR** | ❌ ABSENT | ProjectOracle | Temporal edge validation, impulse response functions. |
| 83 | **Copula models (joint tail risk)** | ❌ ABSENT | ProjectOracle | Clayton/Gumbel/Student-t copulas, time-varying tail dependence. |
| 84 | **Game theory (Nash equilibrium)** | ❌ ABSENT | ProjectOracle | Strategic equilibria for geopolitical/economic scenarios. |
| 85 | **Evidence chain confidence computation** | ❌ ABSENT | ProjectOracle | Mathematical confidence from evidence chain with per-hop decay, not agent self-reporting. |
| 86 | **Brier score calibration** | ❌ ABSENT | ProjectOracle | Per-agent prediction accuracy, ±20% auto-correction guardrails, monthly evolution reports. |

---

## 6. LLM, Model & Provider Infrastructure

| # | Feature | Status | Source(s) | Details |
|---|---|---|---|---|
| 87 | **Local VRAG provider** | ✅ DONE | — | Default embedding + reranking + LLM provider. |
| 88 | **Jina embedding provider** | ✅ DONE | — | Configurable, requires API key, dimension checks. |
| 89 | **Jina reranker provider** | ✅ DONE | — | Configurable, requires API key. |
| 90 | **OpenAI-compatible LLM** | ✅ DONE | — | Configurable base URL + model. |
| 91 | **Ollama adapter** | ❌ ABSENT | Ouroboros | Ouroboros has `OllamaAdapter`. triple-hybrid has no Ollama support. |
| 92 | **HTTP inference client** | ⚠️ PARTIAL | Ouroboros | Local VRAG uses HTTP. Ouroboros has `HTTPInferenceClient` with aggressive loopback guards, 503/429/timeout handling, retries, SSE streaming — more robust pattern. |
| 93 | **Model readiness pre-flight** | ⚠️ PARTIAL | Ouroboros, embed-rerank-ocr | `thr doctor` checks config + deps + PostgreSQL. Missing: active provider endpoint probing (chat/embed/rerank/OCR) like Ouroboros's `model_setup/validation.py` and embed-rerank-ocr's dashboard probes. |
| 94 | **Model variant swapping** | ❌ ABSENT | embed-rerank-ocr-server | Dashboard-managed: preflight → download → swap → rollback with drain. No downtime. |
| 95 | **Runtime DB overlay for config** | ⚠️ PARTIAL | Ouroboros | `RuntimeConfigOverrideResult` exists in `config.py`. Missing: full audit trail, dedupe keys, persistence like Ouroboros's `model_setup`. |
| 96 | **Admin model setup dashboard** | ❌ ABSENT | Ouroboros | Ouroboros has `/admin/model-setup` with runtime overlay, validation, save/reset, audit trail, dedupe jobs. |
| 97 | **Grammar-constrained LLM output** | ❌ ABSENT | Ouroboros | `StructuredOutputMixin` — JSON schema enforcement + retry prompts. triple-hybrid has no structured output enforcement. |
| 98 | **2-tier LLM cost routing** | ❌ ABSENT | ProjectOracle | Cheap model (gpt-4o-mini) for NER/classification, expensive (gpt-4o) for reasoning. Batch API for 50% cost reduction. |
| 99 | **Streaming chat SSE** | ❌ ABSENT | embed-rerank-ocr-server | embed-rerank-ocr has SSE streaming. triple-hybrid's `rag_answer_timeout=5.0` suggests synchronous answers. |

---

## 7. Memory, Persistence & State

| # | Feature | Status | Source(s) | Details |
|---|---|---|---|---|
| 100 | **Postgres-backed memory** | ✅ DONE | — | `memory.py` — temporal memory boundary, Postgres baseline. |
| 101 | **Graphiti memory** | 🔧 SCAFFOLD | — | Config fields exist, not wired. |
| 102 | **Mem0 memory** | 🔧 SCAFFOLD | — | Config fields exist, not wired. |
| 103 | **Session state (SQLite/Supabase)** | ⚠️ PARTIAL | Ouroboros | Ouroboros has `SessionStore` with expiring sessions in SQLite. triple-hybrid uses Postgres but less structured session management. |
| 104 | **Zep Cloud integration** | ❌ ABSENT | MiroFish | MiroFish uses Zep Cloud for episodic memory. Ouroboros replaced Zep with local SQLite; has 1343-line parity characterization suite. |
| 105 | **Memory compression** | 🔧 SCAFFOLD | — | `research.memory_compression` in capability registry — `SCAFFOLD_ONLY`, `runtime_selectable=False`. |
| 106 | **Selective forgetting / decay-based archiving** | ❌ ABSENT | karpathy-knowledge | Prune stale chunks based on access patterns and age. |
| 107 | **index.md + log.md for retrieval** | ❌ ABSENT | karpathy-knowledge | Lightweight content catalog + append-only operation history. |

---

## 8. Web Search & External Data

| # | Feature | Status | Source(s) | Details |
|---|---|---|---|---|
| 108 | **Web search framework** | 🚫 GATED | — | `web_search.py` — `DisabledWebSearchProvider` (always `[]`), `FakeWebSearchProvider`. |
| 109 | **SearXNG provider** | 🔧 SCAFFOLD | Ouroboros | Config fields, disabled. Ouroboros uses SearXNG as default web search. |
| 110 | **Brave search provider** | 🔧 SCAFFOLD | — | Config fields, API key, disabled. |
| 111 | **Exa search provider** | 🔧 SCAFFOLD | — | Config fields, API key, disabled. |
| 112 | **Web search security (SSRF, URL validation)** | ✅ DONE | — | Endpoint validation, blocklisted URLs, safe defaults. |
| 113 | **Web result fetching (Playwright)** | ❌ ABSENT | Ouroboros | Ouroboros uses `playwright` for JavaScript-rendered pages, `readability-lxml` for content extraction. |
| 114 | **GDELT event ingestion** | ❌ ABSENT | ProjectOracle | 15-min polling, CAMEO-coded events, 65 languages, free. |
| 115 | **RSS feed ingestion** | ❌ ABSENT | ProjectOracle | `fastfeedparser` (25x faster) + `trafilatura` (0.958 F1). |
| 116 | **Bluesky Jetstream (social sentiment)** | ❌ ABSENT | ProjectOracle | WebSocket firehose, no auth, no rate limits, free. |
| 117 | **Prediction markets integration** | ❌ ABSENT | ProjectOracle | Polymarket/Kalshi market-implied odds as external signal. |
| 118 | **Institutional monitoring (changedetection.io)** | ❌ ABSENT | ProjectOracle | Docker + Playwright, webhook on page change. |

---

## 9. Vault, Export & Knowledge Management

| # | Feature | Status | Source(s) | Details |
|---|---|---|---|---|
| 119 | **Code wiki export** | ✅ DONE | — | `export/wiki_export_service.py` — deterministic, code-only. |
| 120 | **General markdown vault export** | ❌ ABSENT | Ouroboros | Ouroboros emits Obsidian-compatible frontmatter, preserves user edits, renders query answers as files. |
| 121 | **Vault linting** | ❌ ABSENT | Ouroboros | Checks for broken links, stale content, structural issues. |
| 122 | **File-answer to vault** | ❌ ABSENT | Ouroboros | Query answers persisted as vault notes. |

---

## 10. API, Dashboard & UI

| # | Feature | Status | Source(s) | Details |
|---|---|---|---|---|
| 123 | **Dashboard RAG studio** | ⚠️ PARTIAL | — | FastAPI backend (8009) + React/Vite frontend (5173). |
| 124 | **MCP read-only adapter** | 🚫 GATED | voice-agent-v5 | 8 read-only tools, disabled by default. voice-agent-v5 had 63 MCP tools (CRM, Calendar, Email, WhatsApp). |
| 125 | **Governance CLI v1** | ✅ DONE | — | 7 commands: doctor, lint, graph-check, provenance-check, eval-gates, export-wiki, stale-claims. |
| 126 | **HTMX dashboard** | ❌ ABSENT | Ouroboros | Ouroboros uses FastAPI + HTMX server-rendered UI with partials. Lighter than React SPA. |
| 127 | **HTTPS with TLS** | ✅ DONE | embed-rerank-ocr-server | Self-signed certs. embed-rerank-ocr also supports TLS with configurable cert/key paths. |
| 128 | **Multi-step wizard UI** | ❌ ABSENT | MiroFish | Vue 3 wizard: upload → graph → configure → simulate → report → interact. |
| 129 | **History/replay UI** | ❌ ABSENT | MiroFish | Modal replay, route jumping, project history cards. |
| 130 | **D3 graph visualization** | ⚠️ PARTIAL | MiroFish | Current: reagraph. MiroFish has `GraphPanel.vue` (1423 lines) with D3 force layout, node/edge details, self-loop grouping. |
| 131 | **Flow editor for pipeline builder** | ❌ ABSENT | Eigent | React Flow visual workflow builder. |
| 132 | **Bidirectional chat UI** | ❌ ABSENT | MiroFish | Chat with ReportAgent AND with any simulated agent. |
| 133 | **Prometheus metrics** | ❌ ABSENT | voice-agent-v5 | voice-agent-v5 had `/metrics` endpoint, `duplicate_final_dropped` counter. |
| 134 | **GPU telemetry dashboard** | ❌ ABSENT | embed-rerank-ocr-server | Real-time GPU memory, utilization, request stats via SSE. |

---

## 11. Evaluation, Testing & Quality

| # | Feature | Status | Source(s) | Details |
|---|---|---|---|---|
| 135 | **Evaluation framework** | ✅ DONE | — | `evaluation/` — NDCG, MRR, Recall, LLM-as-Judge. |
| 136 | **Eval gate system** | ✅ DONE | — | Capability registry with eval gates. |
| 137 | **VCR cassette testing** | ❌ ABSENT | Ouroboros | `pytest-recording` + `vcrpy` for deterministic HTTP/LLM tests. No equivalent in triple-hybrid. |
| 138 | **Parity/migration testing** | ❌ ABSENT | Ouroboros | Ouroboros has 1343-line Zep parity characterization suite. |
| 139 | **Tool validation harness** | ❌ ABSENT | voice-agent-v5 | voice-agent-v5 had `tool_validator.py` validating tool schemas against OpenAI Responses API. |
| 140 | **End-to-end platform tests** | ✅ DONE | Ouroboros | `test_end_to_end_platform_flow.py`. Ouroboros has similar E2E (ingest → research → render → lint → status). |

---

## 12. Security, Observability & Operations

| # | Feature | Status | Source(s) | Details |
|---|---|---|---|---|
| 141 | **Tenant isolation** | ✅ DONE | — | `TenantPolicyService`, RLS helpers, collection sensitivity. |
| 142 | **Provider endpoint security** | ✅ DONE | — | Loopback/link-local/metadata/private endpoint rejection. |
| 143 | **Secret redaction** | ✅ DONE | — | API keys masked, prompts/documents hashed in traces. |
| 144 | **Observability (OTel)** | ✅ DONE | — | Redacted local/OTel-ready traces. |
| 145 | **Langfuse observability** | 🔧 SCAFFOLD | — | Config fields, optional, not assumed present. |
| 146 | **Query traces** | ✅ DONE | — | Persisted with redacted telemetry. |
| 147 | **Dashboard feedback** | ✅ DONE | — | Persisted for audit and evaluation. |
| 148 | **Rate limiting** | ⚠️ PARTIAL | Ouroboros | `rate_limiter.py` exists. Ouroboros has SQLite-backed rate limiting with per-IP/per-session granularity — more complete pattern. |
| 149 | **Request ID middleware** | ❌ ABSENT | Ouroboros | Ouroboros injects request IDs, access logs, security headers, body-size limits. |
| 150 | **Vault governance (AGENT_SCHEMA.md)** | ❌ ABSENT | Ouroboros | Contract for agent behavior — preserve edits, no auto-resolve disputes. |
| 151 | **Workflow jobs** | ✅ DONE | — | Postgres-backed durable jobs, idempotency keys. |
| 152 | **Temporal workflows** | 🔧 SCAFFOLD | — | Config fields, optional, disabled unless deployed. |
| 153 | **Docker runtime management** | ❌ ABSENT | voice-agent-v5 | Health/drain/resume lifecycle for Docker workers. |

---

## 13. Configuration & Developer Experience

| # | Feature | Status | Source(s) | Details |
|---|---|---|---|---|
| 154 | **Capability registry** | ✅ DONE | — | Machine-readable, with eval gates, tenant overrides, policy checks. |
| 155 | **Config migration for legacy keys** | ✅ DONE | — | `LEGACY_CONFIG_KEY_MAP`, in-memory migration, redacted warnings. |
| 156 | **Runtime config overrides** | ⚠️ PARTIAL | Ouroboros | `validate_runtime_config_overrides()` exists. Missing: full audit trail. |
| 157 | **Config file (TOML) alternative** | ❌ ABSENT | Ouroboros | Ouroboros supports `ouroboros.toml` for configuration. triple-hybrid is env-only. |
| 158 | **FastAPI OpenAPI docs** | ✅ DONE | — | `/docs`, `/v1/*` endpoints. |
| 159 | **CLI (thr)** | ✅ DONE | — | `thr ingest`, `thr retrieve`, governance commands. |
| 160 | **Hermes-compatible agent skill** | ❌ ABSENT | Ouroboros | Ouroboros ships `skills/ouroboros/SKILL.md` (603 lines) for Hermes agent operation. |

---

## 14. Cross-Cutting Architectural Patterns (Not Yet Adopted)

| # | Pattern | Source(s) | Value |
|---|---|---|---|
| 161 | **Pluggable strategy pattern** | Ouroboros | SelfRAGStrategy / AgenticRAGStrategy / CorrectiveRAGStrategy as swappable classes |
| 162 | **Keep-both dispute semantics** | Ouroboros | Contradictory facts preserved with contestation markers, not auto-resolved |
| 163 | **Dual-DB separation** | ProjectOracle | PostgreSQL (docs/chunks/embeddings) + dedicated graph DB (TigerGraph/Neo4j) |
| 164 | **Continuous loop design** | Ouroboros, ProjectOracle | Architecture designed for 24/7 operation from day 1 |
| 165 | **File-based IPC for workers** | MiroFish | Flask ↔ subprocess communication via `ipc_commands/` / `ipc_responses/` |
| 166 | **Dynamic centrality recomputation** | ProjectOracle | Graph centrality shifts during crises — recompute after every major event |
| 167 | **Symbiotic reuse** | ProjectOracle | ProjectOracle explicitly reuses triple-hybrid-rag's ingestion — bidirectional benefit |
| 168 | **Filing answers back into corpus** | karpathy-knowledge, Ouroboros | Persist generated answers as wiki entries for compounding knowledge |

---

## 15. Cross-Repository Convergence Patterns

Several ideas appear in **multiple research sources**, indicating high-confidence patterns:

| Pattern | Ouroboros | MiroFish | ProjectOracle | embed-rerank-ocr |
|---|---|---|---|---|
| **Contradiction/contestation** | Keep-both semantics | — | Blind voting + supermajority | — |
| **Graph write serialization** | Single-writer queue | File-based IPC | Cascade re-evaluation | — |
| **Agent tool registry** | Tool registry + checkpointing | ReAct + tool parsing | 36 tools, 5 categories | — |
| **Multi-strategy retrieval** | RRF + adaptive + agentic | insight_forge, panorama, quick, interview | graph_query + ad-hoc tools | — |
| **Temporal awareness** | Investigation cooldown | Dynamic temporal memory | Bi-temporal + decay rates | — |
| **Model readiness** | Pre-flight validation | Config.validate() | Health checks (TG+PG+Redis) | Dashboard model probes |
| **3-tier dedup** | — | — | SHA-256 + MinHash + semantic | — |
| **Importance scoring** | — | — | TEXXR multi-signal | — |
| **Structured output** | Grammar-constrained JSON | JSON repair | Instructor + strict mode | — |

---

## 16. Summary Statistics

| Status | Count | % |
|---|---|---|
| ✅ DONE (fully implemented, enabled, tested) | 46 | 27.4% |
| ⚠️ PARTIAL (code exists, known gaps) | 17 | 10.1% |
| 🔧 SCAFFOLD (contract exists, not production-ready) | 14 | 8.3% |
| 🚫 GATED (implemented but disabled / behind registry) | 14 | 8.3% |
| ❌ ABSENT (no implementation) | 77 | 45.8% |
| **Total features cataloged** | **168** | 100% |

**Key insight:** 54.2% of all cataloged features are at least partially present (DONE + PARTIAL + SCAFFOLD + GATED). The 77 absent features represent the largest adoption opportunity, concentrated in three source repositories: ProjectOracle (32 features), Ouroboros (22 features), and MiroFish (8 features). The highest-ROI moves are completing scaffolds (14 items) and ungating implemented features (14 items) before building new capabilities.

---

## 17. Prioritized Adoption Roadmap

### Immediate (complete scaffolds, ungate working code)

| Priority | # | Feature | Source | Effort |
|---|---|---|---|---|
| 1 | 5 | **BM25 backend** — wire `rank-bm25`, pass eval gate | Ouroboros | Low |
| 2 | 29 | **Batch embeddings** — switch to `/v1/embeddings/batch` | embed-rerank-ocr | Low |
| 3 | 34 | **3-tier dedup** — add MinHash LSH + semantic tier | ProjectOracle | Medium |
| 4 | 12 | **Staged reranking contracts** — adopt Protocol pattern | Ouroboros | Low |
| 5 | 19 | **L2 retrieval cache** — implement Redis backend | — | Medium |
| 6 | 27 | **OCR backend switching** — wire LightOnOCR/Nemotron | embed-rerank-ocr | Medium |
| 7 | 46 | **Per-triple provenance** — add source/confidence metadata | Ouroboros | Medium |
| 8 | 52 | **Blind voting protocol** — adopt source weights + supermajority | ProjectOracle | Medium |
| 9 | 53 | **Cascade re-evaluation** — dependency graph traversal | ProjectOracle | Medium |
| 10 | 95 | **Runtime DB overlay** — add audit trail + persistence | Ouroboros | Medium |

### Next wave (adopt proven patterns from research sources)

| Priority | # | Feature | Source | Effort |
|---|---|---|---|---|
| 11 | 73 | **Autonomous orchestration loop** | Ouroboros | High |
| 12 | 66 | **Structured tool registry** | ProjectOracle | High |
| 13 | 15 | **LangGraph checkpointing for Agentic RAG** | Ouroboros | High |
| 14 | 67 | **Adversarial synthesis protocol** | ProjectOracle | High |
| 15 | 137 | **VCR cassette testing** | Ouroboros | Low |
| 16 | 97 | **Grammar-constrained LLM output** | Ouroboros | Medium |
| 17 | 57 | **Contradiction detection** | Ouroboros | High |
| 18 | 59 | **Investigation queue** | Ouroboros | Medium |
| 19 | 85 | **Evidence chain confidence** | ProjectOracle | Medium |
| 20 | 120 | **General markdown vault export** | Ouroboros | Medium |

### Strategic horizon

| Feature area | Source | Features |
|---|---|---|
| Quantitative simulation layer | ProjectOracle | Monte Carlo, Bayesian nets, EVT, HMM, game theory (#76-86) |
| Media intelligence pipeline | ProjectOracle | GDELT, RSS, Bluesky, 3-tier dedup (#39, 114-118) |
| Multi-agent workforce | Eigent, MiroFish | Parallel specialized agents, social simulation (#71, 74) |
| 5-layer hierarchical graph | ProjectOracle | Cross-layer edges, typed relationships (#62) |
| Event-sourced graph | ProjectOracle | Append-only facts, never deleted (#56) |
| D3 graph visualization | MiroFish | Force layout, node/edge details (#130) |
| Flow editor | Eigent | React Flow for pipeline builder (#131) |
| Streaming chat SSE | embed-rerank-ocr | Real-time answer generation (#99) |
| Selective forgetting | karpathy-knowledge | Decay-based archiving (#106) |
