# Draft: Research-Backed RAG Enhancements

## Requirements (confirmed)
- User wants to merge findings from new_research.md into the existing triple-hybrid-rag system
- 5 specific enhancements selected from gap analysis
- Full alignment effort — comprehensive implementation with tests

## Technical Decisions

### 1. Community Detection (Leiden Algorithm)
- **Approach**: Python Leiden via graspologic/igraph library
- **Storage**: PostgreSQL — new tables for communities + community summaries
- **Integration**: After graph construction, before retrieval (pre-computed)
- **Purpose**: Enable "Global Search" — holistic queries across entire corpus
- **Key files**: graph/sql_fallback.py (extend), new graph/community.py module

### 2. Trust Hierarchy for Conflict Resolution
- **Approach**: Implement trust scoring when fusion merges contradictory results
- **Ranking**: Graph facts > structured/SQL data > vector semantic text
- **Integration**: Into adaptive fusion layer (retrieval/adaptive_fusion.py)
- **Key files**: retrieval/adaptive_fusion.py (extend), core/fusion.py

### 3. "Lost in the Middle" Context Positioning
- **Approach**: Strategic reordering of context chunks — most relevant at start and end of prompt
- **Integration**: Post-compression, pre-prompt-construction step
- **Key files**: retrieval/context_compression.py (extend or new module)

### 4. Matryoshka Representation Learning (MRL) Truncation
- **Approach**: Config-level embedding dimension truncation
- **Parameter**: New `embedding_dimensions` field in RAGConfig with optional truncation
- **Integration**: Applied at embedding time in embedder modules
- **Key files**: config.py, core/embedder.py, core/jina_embedder.py

### 5. ColBERT Late Interaction Reranker
- **Approach**: Integrate ColBERT as a reranking stage (not full retriever)
- **Position**: Between bi-encoder filter and cross-encoder LLM scoring
- **Integration**: New stage in multi_stage_rerank.py pipeline
- **Key files**: retrieval/multi_stage_rerank.py (extend), new core/colbert_reranker.py

## Test Strategy Decision
- **Infrastructure exists**: YES (pytest + pytest-asyncio)
- **Automated tests**: YES (tests after implementation)
- **Framework**: pytest
- **Agent-Executed QA**: ALWAYS (mandatory for all tasks)

## Scope Boundaries
- INCLUDE: All 5 enhancements listed above, with tests and config integration
- EXCLUDE: Jina v4 native multimodal upgrade, ColBERT as full retriever, benchmarking scripts

## Research Findings (from new_research.md)
- Leiden algorithm for hierarchical community detection — enables global search across thousands of docs
- Matryoshka Representation Learning: truncate 3072→512 dims with ~95% precision retention
- Trust hierarchy: graph > structured > vector for conflict resolution
- "Lost in the Middle": LLMs struggle with mid-context info; position key facts at start/end
- ColBERT late interaction: MaxSim token-level matching, 20-50ms latency, 80-90% NDCG@10
- Cross-encoder accuracy: 85-96% NDCG@10 but 120-800ms latency
- RRF fusion standard parameter k=60 (matches existing codebase)

## Existing Architecture (from exploration)
- Retrieval: semantic + lexical + graph + SPLADE (4 channels)
- Fusion: core RRF (k=60) + AdaptiveRRFFusion with query-aware weight prediction
- Reranking: multi-stage (bi-encoder → LLM cross-encoder → MMR)
- Embedders: Jina cloud + Local Visual RAG + OpenAI-compatible factory
- Graph: SQL-based entity/relation traversal via PostgreSQL
- Chunking: HierarchicalChunker (parent/child) + SemanticChunker
- Query: HyDE + HyDE Ensemble + query expansion + PRF + RAG-Fusion + decomposition
- Routing: QueryClassifier + QueryRouter + AdaptiveRouter
- Agentic: AgenticRAG + Self-RAG + Corrective RAG
- Context: ContextCompressor (extractive/abstractive/hybrid) with caching
- Observability: RAGObserver pipeline instrumentation
