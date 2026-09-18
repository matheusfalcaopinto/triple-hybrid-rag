# API Reference

## Python Library Modules

This reference catalogs the `triple_hybrid_rag` Python package surface. Import paths
follow the `triple_hybrid_rag.<package>.<module>` convention.

---

### Core Services

| Module | Import | Description |
|--------|--------|-------------|
| `config` | `triple_hybrid_rag.config` | `RAGConfig(BaseSettings)` — single source of all feature flags, provider endpoints, and operational parameters. Access via `get_settings()`. |
| `types` | `triple_hybrid_rag.types` | Shared dataclasses: `SearchResult`, `Document`, `Chunk`, `TripleProvenance`, `Evidence`. |
| `capabilities` | `triple_hybrid_rag.capabilities` | Capability registry and feature-flag gate resolution. Defines `CapabilityLifecycle` (absent → production_ready) and runtime maturity checks. |
| `loop_manager` | `triple_hybrid_rag.core.loop_manager` | `LoopManager` — 24/7 async loop for recurring background tasks with graceful shutdown, health monitoring, and per-task status tracking. |

---

### Retrieval & Search

| Module | Import | Description |
|--------|--------|-------------|
| `hyde` | `triple_hybrid_rag.retrieval.hyde` | `HyDEGenerator` — hypothetical document embeddings for bridging the semantic gap. |
| `query_expansion` | `triple_hybrid_rag.retrieval.query_expansion` | `QueryExpander` — multi-query generation and pseudo-relevance feedback. |
| `self_rag` | `triple_hybrid_rag.retrieval.self_rag` | `SelfRAG` — self-reflective retrieval with relevance assessment and iteration. |
| `corrective_rag` | `triple_hybrid_rag.retrieval.corrective_rag` | `CorrectiveRAG` — dynamic knowledge refinement with web-search fallback. |
| `agentic_rag` | `triple_hybrid_rag.retrieval.agentic_rag` | `AgenticRAG` — tool-using agents with ReAct reasoning. |
| `splade` | `triple_hybrid_rag.retrieval.splade` | `SPLADEBuilder` — learned sparse lexical representations. |
| `diversity` | `triple_hybrid_rag.retrieval.diversity` | `DiversityOptimizer` — MMR and source-diversity result diversification. |
| `context_compression` | `triple_hybrid_rag.retrieval.context_compression` | LLM-based extractive context compression. |
| `adaptive_fusion` | `triple_hybrid_rag.retrieval.adaptive_fusion` | Query-aware RRF weight tuning across retrieval channels. |
| `multi_stage_rerank` | `triple_hybrid_rag.retrieval.multi_stage_rerank` | Progressive refinement pipeline (bi-encoder → cross-encoder → MMR). |
| `hierarchical` | `triple_hybrid_rag.retrieval.hierarchical` | Parent-document retrieval with child-chunk indexing. |
| `multimodal` | `triple_hybrid_rag.retrieval.multimodal` | `MultimodalRetriever` — cross-modality retrieval (text, table, code, image). |
| `caching` | `triple_hybrid_rag.retrieval.caching` | Semantic-similarity query cache. |
| `batch` | `triple_hybrid_rag.retrieval.batch` | Concurrent batch retrieval with rate limiting. |
| `observability` | `triple_hybrid_rag.retrieval.observability` | Retrieval-specific metrics and trace export. |
| `context_packing` | `triple_hybrid_rag.retrieval.context_packing` | Intelligent token-budget-aware context window packing. |
| `query_features` | `triple_hybrid_rag.retrieval.query_features` | Dynamic query feature extraction for adaptive routing. |
| `strategies` | `triple_hybrid_rag.retrieval.strategies` | Pluggable strategy pattern — swappable SelfRAG/Agentic/Corrective implementations. |
| `stores` | `triple_hybrid_rag.retrieval.stores` | BM25 lexical store and vector store backends. |
| `service` | `triple_hybrid_rag.retrieval.service` | `CanonicalRetrievalService` — unified retrieval entry point. |

---

### Embedding & Reranking

| Module | Import | Description |
|--------|--------|-------------|
| `embedder` | `triple_hybrid_rag.core.embedder` | `get_embedder()` — factory for Jina, local, or local_vrag embedding providers. |
| `jina_embedder` | `triple_hybrid_rag.core.jina_embedder` | Jina AI cloud embedding client (text + image multimodal). |
| `local_vrag_embedder` | `triple_hybrid_rag.core.local_vrag_embedder` | Local Qwen3-VL embedding provider with Matryoshka truncation. |
| `reranker` | `triple_hybrid_rag.core.reranker` | `Reranker` — cross-encoder and listwise reranking providers. |
| `jina_reranker` | `triple_hybrid_rag.core.jina_reranker` | Jina AI cloud reranker client. |
| `local_vrag_reranker` | `triple_hybrid_rag.core.local_vrag_reranker` | Local reranking provider. |
| `embedding_cache` | `triple_hybrid_rag.core.embedding_cache` | Content-hash-based embedding cache with Postgres backend. |
| `rate_limiter` | `triple_hybrid_rag.core.rate_limiter` | Token-bucket rate limiter for external API calls. |
| `cost_router` | `triple_hybrid_rag.core.cost_router` | 2-tier LLM cost routing (cheap model for simple tasks, expensive for complex). |
| `model_swap` | `triple_hybrid_rag.core.model_swap` | Runtime model variant swapping without restart. |
| `http_client` | `triple_hybrid_rag.core.http_client` | Shared `InferenceClient` with retry, timeout, and TLS. |
| `ollama_adapter` | `triple_hybrid_rag.core.ollama_adapter` | Ollama local server adapter for embeddings and chat. |
| `structured_output` | `triple_hybrid_rag.core.structured_output` | Grammar-constrained JSON output validation. |

---

### Ingestion & Document Processing

| Module | Import | Description |
|--------|--------|-------------|
| `chunker` | `triple_hybrid_rag.core.chunker` | `HierarchicalChunker` — parent/child chunking with semantic boundaries. |
| `semantic_chunker` | `triple_hybrid_rag.ingestion.semantic_chunker` | `SemanticChunker` — embedding-similarity-based boundary detection. |
| `semantic_boundary_planner` | `triple_hybrid_rag.core.semantic_boundary_planner` | NLP-aware sentence/paragraph boundary planning. |
| `loaders` | `triple_hybrid_rag.ingestion.loaders` | File loaders: PDF, DOCX, XLSX, CSV, TXT, MD, images. |
| `ocr` | `triple_hybrid_rag.ingestion.ocr` | OCR processing with Gundam tiling and backend switching. |
| `local_vrag_ocr` | `triple_hybrid_rag.core.local_vrag_ocr` | Local OCR provider. |
| `pipeline` | `triple_hybrid_rag.ingestion.pipeline` | Pipelined ingestion with job tracking and receipts. |
| `answer_to_corpus` | `triple_hybrid_rag.ingestion.answer_to_corpus` | Filing query answers back into the document corpus with provenance. |
| `feed_ingestion` | `triple_hybrid_rag.ingestion.feed_ingestion` | RSS/Atom feed ingestion with scheduling. |
| `gdelt` | `triple_hybrid_rag.ingestion.gdelt` | GDELT event database ingestion (global news events). |

---

### Code Tools

| Module | Import | Description |
|--------|--------|-------------|
| `code_graph` | `triple_hybrid_rag.code_graph` | Code graph persistence — AST extraction, symbol resolution, and graph storage. |
| `code_blast_radius` | `triple_hybrid_rag.code_blast_radius` | Static blast-radius analysis — impact assessment of code changes. |
| `code_source_scanner` | `triple_hybrid_rag.code_source_scanner` | Safe source scanner — language detection, dependency extraction, license review. |
| `code_ast_chunker` | `triple_hybrid_rag.code_ast_chunker` | AST-aware code chunking for retrieval-optimized code splitting. |
| `code_ingestion_contract` | `triple_hybrid_rag.code_ingestion_contract` | Code ingestion contracts — supported languages, node/relation types, parse statuses. |

---

### Graph & Knowledge Representation

| Module | Import | Description |
|--------|--------|-------------|
| `schema` | `triple_hybrid_rag.graph.schema` | `GraphEntity`, `GraphRelationship`, `EntityMention` dataclasses. |
| `sql_fallback` | `triple_hybrid_rag.graph.sql_fallback` | SQL-based graph search via recursive CTEs (no PuppyGraph required). |
| `backends` | `triple_hybrid_rag.graph.backends` | `GraphDBRouter` — dual-DB graph router dispatching per-tenant to PuppyGraph/Neo4j/SQL. |
| `puppygraph` | `triple_hybrid_rag.graph.puppygraph` | PuppyGraph Cypher client via Bolt protocol. |
| `neo4j_adapter` | `triple_hybrid_rag.graph.neo4j_adapter` | Neo4j graph adapter with Cypher translation. |
| `tigergraph` | `triple_hybrid_rag.graph.tigergraph` | TigerGraph integration stub. |
| `entity_extractor` | `triple_hybrid_rag.core.entity_extractor` | GPT-based NER + relation extraction during ingestion. |
| `ontology_suggestions` | `triple_hybrid_rag.graph.ontology_suggestions` | Ontology suggestion engine for relationship type classification. |
| `claim_chains` | `triple_hybrid_rag.graph.claim_chains` | `ClaimChainService` — disputed fact tracking with keep-both semantics and blind voting. |
| `voting` | `triple_hybrid_rag.graph.voting` | Blind voting protocol for contested graph claims. |
| `fact_promotion` | `triple_hybrid_rag.graph.fact_promotion` | Candidate fact promotion pipeline from claims to verified facts. |
| `evidence_chain` | `triple_hybrid_rag.graph.evidence_chain` | Evidence chain confidence computation across graph paths. |
| `cascade_reeval` | `triple_hybrid_rag.graph.cascade_reeval` | Cascade re-evaluation — downstream fact updates when upstream changes. |
| `event_sourcing` | `triple_hybrid_rag.graph.event_sourcing` | Append-only event-sourced graph with projections. |
| `contradiction_detection` | `triple_hybrid_rag.graph.contradiction_detection` | Contradiction detection across graph triples. |
| `temporal_decay` | `triple_hybrid_rag.graph.temporal_decay` | Temporal decay by information type and source credibility. |
| `importance` | `triple_hybrid_rag.graph.importance` | TEXXR importance scoring for entity and relationship ranking. |
| `credibility` | `triple_hybrid_rag.graph.credibility` | Source credibility hierarchy and scoring. |
| `granger_causality` | `triple_hybrid_rag.graph.granger_causality` | Granger causality edge validation for temporal graph edges. |
| `investigation_queue` | `triple_hybrid_rag.graph.investigation_queue` | Investigation queue for unresolved graph claims. |
| `networkx_traversal` | `triple_hybrid_rag.graph.networkx_traversal` | NetworkX graph traversals (centrality, clustering, paths). |
| `write_queue` | `triple_hybrid_rag.graph.write_queue` | Serialized graph write queue for safe concurrent mutations. |

---

### Vault, Export & Knowledge Management

| Module | Import | Description |
|--------|--------|-------------|
| `vault_export` | `triple_hybrid_rag.export.vault_export` | Obsidian-compatible markdown vault export — YAML frontmatter, wiki-links, edit-preserving merges. |
| `vault_governance` | `triple_hybrid_rag.export.vault_governance` | `VaultGovernance` — policy enforcement for exported vaults: link validation, frontmatter checks, tag compliance. |
| `vault_lint` | `triple_hybrid_rag.export.vault_lint` | `VaultLinter` — broken links, stale content, structural issues in Obsidian vaults. |
| `index_log` | `triple_hybrid_rag.export.index_log` | `IndexLog` — content catalog (index.md) and append-only operation history (log.md). |
| `wiki` | `triple_hybrid_rag.export.wiki` | Code wiki export — generates navigable wiki from code graph entities. |
| `wiki_contract` | `triple_hybrid_rag.export.wiki_contract` | Wiki contract definitions — schema for wiki export interoperability. |
| `export_wiki` | `triple_hybrid_rag.governance.export_wiki` | Governance-controlled wiki export pipeline. |

---

### Memory & State

| Module | Import | Description |
|--------|--------|-------------|
| `memory` | `triple_hybrid_rag.memory` | Postgres-backed conversation memory with tenant isolation. |
| `memory_graphiti` | `triple_hybrid_rag.memory_graphiti` | Graphiti temporal knowledge graph memory adapter. |
| `memory_mem0` | `triple_hybrid_rag.memory_mem0` | Mem0 memory integration for long-term user memory. |
| `selective_forgetting` | `triple_hybrid_rag.memory.selective_forgetting` | Decay-based archiving and selective memory pruning by relevance and age. |
| `zep_adapter` | `triple_hybrid_rag.memory.zep_adapter` | Zep Cloud memory adapter for persistent conversation history. |

---

### Web & External Data

| Module | Import | Description |
|--------|--------|-------------|
| `fetcher` | `triple_hybrid_rag.web.fetcher` | Web page fetcher with Playwright/readability — full-page extraction and content cleaning. |
| `bluesky_jetstream` | `triple_hybrid_rag.web.bluesky_jetstream` | Bluesky Jetstream consumer — real-time social sentiment ingestion. |
| `prediction_markets` | `triple_hybrid_rag.web.prediction_markets` | Prediction markets integration — Polymarket/Manifold market data ingestion. |
| `institutional_monitor` | `triple_hybrid_rag.web.institutional_monitor` | Institutional monitoring via changedetection.io — track government/institution publication changes. |

---

### Analytics & Quantitative Layer

| Module | Import | Description |
|--------|--------|-------------|
| `monte_carlo` | `triple_hybrid_rag.analytics.monte_carlo` | Monte Carlo simulation with parameter distributions and confidence intervals. |
| `bayesian` | `triple_hybrid_rag.analytics.bayesian` | Bayesian networks with do-calculus for causal inference. |
| `network_analytics` | `triple_hybrid_rag.analytics.network_analytics` | Network centrality, contagion models, and graph metrics. |
| `evt` | `triple_hybrid_rag.analytics.evt` | Extreme value theory — tail risk estimation with GEV/GPD fitting. |
| `hmm` | `triple_hybrid_rag.analytics.hmm` | Hidden Markov models for regime detection in time series. |
| `information_theory` | `triple_hybrid_rag.analytics.information_theory` | Information theory metrics — entropy, mutual information, KL divergence. |
| `time_series` | `triple_hybrid_rag.analytics.time_series` | Granger causality + VAR models for temporal edge validation. |
| `copula` | `triple_hybrid_rag.analytics.copula` | Copula models — joint tail risk and dependence structure estimation. |
| `game_theory` | `triple_hybrid_rag.analytics.game_theory` | Game theory — Nash equilibrium computation for multi-agent scenarios. |

---

### Governance & Quality

| Module | Import | Description |
|--------|--------|-------------|
| `config_governance` | `triple_hybrid_rag.governance.config_governance` | Config migration, validation, and consistency enforcement. |
| `eval_gates` | `triple_hybrid_rag.governance.eval_gates` | Evaluation gate system — quality thresholds for feature promotion. |
| `graph_check` | `triple_hybrid_rag.governance.graph_check` | Graph integrity checks — orphan detection, consistency validation. |
| `lint` | `triple_hybrid_rag.governance.lint` | Configuration and schema linting with rule-based checks. |
| `doctor` | `triple_hybrid_rag.governance.doctor` | `Doctor` — system health diagnostics: DB connectivity, provider readiness, config validity. |
| `stale_claims` | `triple_hybrid_rag.governance.stale_claims` | Stale claim detection — identify and archive outdated graph claims. |

---

### Evaluation & Testing

| Module | Import | Description |
|--------|--------|-------------|
| `metrics` | `triple_hybrid_rag.evaluation.metrics` | RAGAS metrics — faithfulness, relevance, coverage, precision, recall, MRR, NDCG. |
| `judge` | `triple_hybrid_rag.evaluation.judge` | LLM-as-Judge — automated quality evaluation with rubric scoring. |
| `harness` | `triple_hybrid_rag.evaluation.harness` | Test harness for deterministic evaluation runs. |
| `tool_validator` | `triple_hybrid_rag.tool_validator` | Tool validation harness for structured tool output verification. |

---

### Infrastructure & Integration

| Module | Import | Description |
|--------|--------|-------------|
| `ipc` | `triple_hybrid_rag.infrastructure.ipc` | `IPCWorker` — file-based IPC with atomic writes and response polling. |
| `docker_runtime` | `triple_hybrid_rag.infrastructure.docker_runtime` | Docker runtime management — container lifecycle for provider backends. |
| `project_oracle` | `triple_hybrid_rag.integration.project_oracle` | `ProjectOracleAdapter` — symbiotic reuse adapter for corpus export/import. |
| `mcp_adapter` | `triple_hybrid_rag.mcp_adapter` | MCP read-only adapter — exposes retrieval, ingest, metrics, graph as MCP tools. |
| `prometheus_metrics` | `triple_hybrid_rag.prometheus_metrics` | Prometheus metrics with dependency-free in-memory registry. |
| `observability` | `triple_hybrid_rag.observability` | Standalone observability — OpenTelemetry tracing, span export, log correlation. |
| `rollback` | `triple_hybrid_rag.rollback` | Feature rollback support — safe disable paths for all gated features. |

---

### Pipeline

| Module | Import | Description |
|--------|--------|-------------|
| `builder` | `triple_hybrid_rag.pipeline.builder` | `PipelineBuilder` — fluent API for composing retrieval pipelines. |
| `enhanced_rag` | `triple_hybrid_rag.pipeline.enhanced_rag` | `EnhancedRAGPipeline` — full orchestration with all retrieval enhancements. |

---

## Dashboard API Contracts

The dashboard exposes stable `/v1/*` routes for LLM profile management, analytics, and retrieval,
plus compatibility `/api/*` routes.

### Canonical `/v1` Contract Snapshot

These routes are implemented in the FastAPI app and are the documented baseline for new clients.
Advanced or provider-backed behavior remains gated; route presence is not live provider evidence.

| Method | Path | Purpose |
|--------|------|---------|
| `GET` | `/v1/documents` | List tenant-scoped documents. |
| `GET` | `/v1/evals` | Report configured evaluation gate state. |
| `POST` | `/v1/feedback` | Record dashboard feedback. |
| `GET` | `/v1/graphs` | Return tenant-scoped graph data. |
| `GET` | `/v1/providers` | List provider registry entries. |
| `GET` | `/v1/providers/config` | Return redacted provider configuration. |
| `POST` | `/v1/providers/readiness` | Check readiness without unsafe live calls by default. |
| `POST` | `/v1/query` | Run retrieval and return evidence-bearing results. |
| `GET` | `/v1/traces` | List redacted query traces. |
| `GET` | `/v1/traces/{trace_id}` | Return one redacted trace. |

`/v1/query` responses preserve `api_version`, `search_results`, `trace_id`,
`channels`, `evidence`, `citations`, `rerank_scores`, `graph_paths`,
`verification_status`, `answer_status`, and `generation_status`. Answer states are
`retrieval_only`, `generated`, `refused`, and `verification_failed`.

Provider readiness uses these condition names: `Configured`, `PolicyAllowed`,
`EndpointSafe`, `Reachable`, `Authenticated`, `ModelCompatible`,
`DimensionsCompatible`, and `Ready`. When no key or endpoint should be used, the
response uses `connection_attempted=false`; fake and test-only providers must not
appear as production-ready runtime options. Live provider tests are opt in and
readiness shape alone is not live provider evidence.

### LLM Profiles (`/v1/llm-profiles`)

| Route | Method | Purpose |
|-------|--------|---------|
| `/v1/llm-profiles` | GET | List profiles, launch catalog, warnings, active profile ID. |
| `/v1/llm-profiles` | POST | Create a profile. Secret fields accepted as write-only inputs. |
| `/v1/llm-profiles/{profile_id}` | PATCH | Update profile fields or replace/clear the stored API key. |
| `/v1/llm-profiles/{profile_id}` | DELETE | Delete a tenant profile. |
| `/v1/llm-profiles/{profile_id}/readiness` | POST | Run readiness checks and cache the result. |
| `/v1/llm-profiles/{profile_id}/activate` | POST | Activate a ready profile for the tenant. |

Secrets are write-only — the API never returns raw or masked API keys. Activation is
readiness-gated with a 15-minute cache window. See [Dashboard README](../dashboard/README.md).

### Analytics (`/v1/analytics`)

| Route | Method | Purpose |
|-------|--------|---------|
| `/v1/analytics/monte-carlo` | POST | Monte Carlo simulation with parameter distributions. |
| `/v1/analytics/causal` | POST | Bayesian causal inference with do-calculus. |
| `/v1/analytics/centrality` | POST | Network centrality and contagion analysis. |
| `/v1/analytics/tail-risk` | POST | Extreme value theory tail risk estimation. |
| `/v1/analytics/regime` | POST | Hidden Markov model regime detection. |
| `/v1/analytics/info-metrics` | POST | Information theory metrics (entropy, MI, KL). |
| `/v1/analytics/time-series` | POST | Granger causality and VAR analysis. |
| `/v1/analytics/copula` | POST | Copula joint tail risk estimation. |
| `/v1/analytics/game-theory` | POST | Nash equilibrium computation. |

### Compatibility Routes (`/api`)

| Route | Method | Purpose |
|-------|--------|---------|
| `/api/health` | GET | Health check. |
| `/api/config` | GET/POST | Configuration management (compatibility surface). |
| `/api/ingest/upload` | POST | File upload for ingestion. |
| `/api/ingest/status/{job_id}` | GET | Ingestion job status. |
| `/api/retrieve` | POST | Triple-hybrid retrieval query. |
| `/api/database/stats` | GET | Database statistics. |
| `/api/database/documents` | GET | List documents. |
| `/api/database/entities` | GET | List entities. |
| `/api/metrics` | GET | Pipeline metrics. |

Compatibility paths such as `/api/config`, `/api/info`, `/api/ingest/upload`, and
`/api/tenants` are dashboard support routes. New integrations should use `/v1/*`
unless a compatibility route is explicitly required.

### Bootstrap Configuration

`.env` is bootstrap-only for provider setup. Operators seed initial runtime settings via `.env`,
then use the dashboard or `/v1/llm-profiles` for ongoing management. The compatibility `/api/config`
surface reports `env_mutated=false` — dashboard flows do not write `.env`.

`RAG_PROVIDER_SECRET_KEY` is required for profile CRUD. Without it the backend fails closed:
secret-writing operations are rejected or migrated without stored secret material.

## Governance CLI v1

Governance commands are a read-only reporting surface for local release checks:
`doctor`, `lint`, `graph-check`, `provenance-check`, `eval-gates`,
`export-wiki`, and `stale-claims`. They support `--json`, `--tenant`,
`--collection`, `--strict`, and `--fail-on warning|error`.

Default runs use no live external API keys and no OpenAI/Jina credentials. DB-backed
checks use tenant-scoped read-only transactions, set tenant context before reading,
redact secrets and raw absolute paths, and don't fix issues. Deferred mutations
include gc, repair, reindex, push, sync, auto-fix, provider config mutation,
ingestion mutation, graph mutation, and review queue mutation.

Exit codes: `0` Pass, `1` findings at or above threshold, `2` Invalid CLI usage,
`3` Dependency unavailable, and `4` Unexpected internal error. JSON reports include
`command`, `status`, `tenant`, `collection`, `summary`, `findings`,
`dependencies`, `metadata`, `resource_type`, and `resource_id`. Text output uses
`Governance <command>: <status>`. `thr lint` means governance/data-contract lint
and doesn't replace `ruff`.

`thr export-wiki` is the controlled export exception. Without `--output`, it prints
a dry-run summary to stdout. With `--output`, Feature D `WikiExportService` writes
only to a new target and refuses existing targets.

## Claim Chain And Export Semantics

Claim links can `supersedes`, `contradicts`, or `invalidates` another tenant-local
claim. The status order for display is `deleted > invalidated > superseded > disputed > active`;
a contradicted claim is not globally false and must remain visible and auditable.
There is no automated contradiction inference and no cross-tenant links.

Export governance records `review_action`, `promotion_conflict`,
`manual_import_metadata`, `invalidation_event`, `stale_span`, `source_event_id`,
`recommended_next_action`, `non_authoritative`, and `review_required`. Claim export
paths use `claims/{claim_id}-{slug}.md` and include `lifecycle_status` plus
`chain_summary`. Traversal is tenant-local and bounded to depth 2.
