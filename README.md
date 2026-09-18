# Triple-Hybrid-RAG

> **Triple-hybrid RAG: lexical + semantic + graph retrieval with gated advanced capabilities**

Triple-Hybrid-RAG is a `1.0.0` Beta library. Its stable baseline is the local,
deterministic lexical/semantic/graph contract; advanced techniques such as HyDE,
Self-RAG, Agentic RAG, and external providers remain optional and are enabled only
through their documented feature flags, policy checks, and evaluation gates.

[![Status](https://img.shields.io/badge/status-1.0.0%20Beta-yellow)]()
[![Python](https://img.shields.io/badge/python-3.12+-blue)]()
[![License](https://img.shields.io/badge/license-MIT-green)]()

## Verification baseline

Release claims are based on reproducible, no-network checks rather than a fixed
test-count badge. The blocking local baseline consists of the curated pytest
groups (`unit`, `contract`, `dashboard`, `all-safe`, and `ci`) with
`--block-network`, full-package mypy, the full configured Ruff lint and formatting
profiles, and sequential frontend lint, Vitest, and build commands. The
[local validation guide](docs/LOCAL_VALIDATION.md) lists the exact commands and
the single deliberately invalid parser fixture excluded from static checks.
Docker, live databases, GPUs, browsers, Playwright, and live providers are
separate opt-in validation profiles.

The canonical feature lifecycle is recorded in `docs/FEATURE_LEDGER.md`; an API
being importable or unit-tested does not by itself make that capability a default
or production-ready runtime path.

## ✨ What's New (Waves 7-14)

### 🧠 Advanced RAG Techniques

- **HyDE (Hypothetical Document Embeddings)** - Bridge semantic gap with generated hypotheticals
- **Self-RAG** - Self-reflective retrieval with relevance assessment
- **Corrective RAG** - Dynamic knowledge refinement and correction
- **Agentic RAG** - Tool-using agents with ReAct reasoning
- **Multi-Query Expansion** - RAG-Fusion with query variants

### ⚡ Performance & Infrastructure

- **Semantic Chunking** - Boundary-aware document splitting
- **Multi-Stage Reranking** - Progressive refinement pipeline
- **Query Caching** - Semantic similarity-based cache
- **Batch Processing** - Concurrent ingestion with rate limiting
- **Observability** - OpenTelemetry tracing and metrics export

### 🎯 Retrieval Enhancements

- **SPLADE Sparse Retrieval** - Learned sparse representations
- **MMR Diversity** - Maximal Marginal Relevance optimization
- **Context Compression** - LLM-based context extraction
- **Adaptive Fusion** - Query-aware weight tuning
- **Pluggable Strategies** - Swappable SelfRAG/Agentic/Corrective implementations

### 📊 Evaluation Framework

- **LLM-as-Judge** - Automated quality evaluation
- **RAGAS Metrics** - Faithfulness, relevance, coverage
- **Retrieval Metrics** - Precision, recall, MRR, NDCG

### 🔬 Graph Governance & Provenance (Wave 8)

- **Blind Voting Protocol** - Contested claim resolution with keep-both semantics
- **Claim Chains** - Disputed fact tracking with cascade re-evaluation
- **Event-Sourced Graph** - Append-only graph with materialized projections
- **Ontology Suggestions** - Automated relationship type classification
- **Graph Backend Router** - Per-tenant dispatch to SQL graph baseline, with optional PuppyGraph/Neo4j backends behind deployment and eval gates

### 📈 Quantitative Analytics (Wave 10)

- **Monte Carlo Simulation** - Parameterized simulations with confidence intervals
- **Bayesian Networks** - Causal inference with do-calculus
- **Extreme Value Theory** - Tail risk estimation (GEV/GPD)
- **Hidden Markov Models** - Regime detection in time series
- **Game Theory** - Nash equilibrium computation
- **Network Analytics** - Centrality, contagion, and graph metrics
- **Information Theory** - Entropy, mutual information, KL divergence

### 🌐 Web Intelligence (Wave 11)

- **GDELT Ingestion** - Global news event database integration
- **RSS/Atom Feed Ingestion** - Scheduled feed processing
- **Bluesky Jetstream** - Real-time social sentiment ingestion
- **Prediction Markets** - Polymarket/Manifold data integration
- **Web Page Fetching** - Playwright/readability extraction
- **Institutional Monitor** - Changedetection.io publication tracking

### 🗄️ Vault, Memory & Export (Wave 12)

- **Obsidian Vault Export** - Markdown export with YAML frontmatter and wiki-links
- **Vault Governance** - Policy enforcement, link validation, tag compliance
- **Vault Linting** - Broken link detection, stale content identification
- **Index/Log Pattern** - Auto-generated index.md and append-only log.md
- **Selective Forgetting** - Decay-based archiving and memory pruning
- **Zep Cloud Memory** - Persistent conversation history adapter
- **Code Wiki Export** - Navigable wiki from code graph entities
- **ProjectOracle Integration** - Symbiotic reuse adapter

### 🖥️ Dashboard (Wave 13)

- **Pipeline Flow Editor** - React Flow drag-drop pipeline builder
- **Bidirectional Chat** - Multi-agent chat with SSE streaming
- **HTMX Dashboard** - Server-rendered HTML partials
- **History Panel** - Query and result replay UI
- **Wizard Flow** - Multi-step setup wizard
- **GPU Telemetry** - GPU utilization monitoring
- **MCP Adapter** - Model Context Protocol read-only tools

### 🏗️ Infrastructure (Wave 14)

- **File-Based IPC** - Atomic command/response messaging between workers
- **Docker Runtime** - Container lifecycle management for providers
- **Continuous Loop Manager** - 24/7 async background task scheduler
- **Config Governance** - Migration, validation, and consistency enforcement
- **Capability Registry** - Feature lifecycle management (absent → production_ready)
- **Prometheus Metrics** - Dependency-free in-memory metrics registry

## 🎯 Core Features

### Triple-Hybrid Search

- **Lexical Search (BM25/FTS)**: PostgreSQL full-text search with ts_rank_cd
- **Semantic Search (HNSW)**: Vector similarity using pgvector with 1024d embeddings
- **Graph Search**: SQL graph traversal by default; PuppyGraph Cypher is an optional backend

### Multimodal Support

- **Text Embeddings**: Qwen3-VL-Embedding-2B (Matryoshka: 2048d → 1024d)
- **Image Embeddings**: Direct vision encoding for image retrieval
- **Mixed Embeddings**: Joint text+image representations
- **Table/Code Support**: Multi-vector retrieval for structured content

### 🚀 Jina AI Integration (NEW)

Triple-Hybrid-RAG now supports **Jina AI cloud API** as an alternative to local models:

| Provider | Model | Use Case |
|----------|-------|----------|
| **jina-embeddings-v4** | 2048d multimodal | Text & image embeddings |
| **jina-reranker-v3** | Listwise reranker | SOTA multilingual reranking |

**Quick Setup:**

```bash
# 1. Get API key from https://jina.ai/?sui=apikey
# 2. Set in .env:
JINA_API_KEY=jina_your-key-here
RAG_EMBED_PROVIDER=jina
RAG_RERANK_PROVIDER=jina
```

**Features:**

- ✅ Multimodal embeddings (text + images in same vector space)
- ✅ Task-specific embeddings (`retrieval.query` vs `retrieval.passage`)
- ✅ Matryoshka truncation (2048d → 1024d)
- ✅ Rate limiting and retry logic
- ✅ Switch between Jina (cloud) and local (Qwen3-VL) via config

**Image Ingestion Modes:**

```bash
# In .env - choose how to process images
RAG_IMAGE_INGESTION_MODE=auto    # System decides (recommended)
RAG_IMAGE_INGESTION_MODE=ocr     # Extract text via OCR
RAG_IMAGE_INGESTION_MODE=direct  # Embed image directly (multimodal)
```

### Hierarchical Chunking

- **Parent Chunks**: 800-1000 tokens for context (stored for LLM)
- **Child Chunks**: ~200 tokens for retrieval (indexed with embeddings)
- **Semantic Boundaries**: NLP-aware sentence and paragraph detection

### Knowledge Graph

- **Entity Extraction**: Optional provider-backed NER/RE during ingestion
- **Relation Mapping**: Typed edges between entities
- **Graph Traversal**: SQL graph baseline; Cypher via opt-in PuppyGraph Bolt profile

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        ENHANCED QUERY PIPELINE                               │
├─────────────────────────────────────────────────────────────────────────────┤
│  User Query                                                                  │
│      │                                                                       │
│      ▼                                                                       │
│  ┌──────────────────┐                                                        │
│  │ Query Router     │ (Route to appropriate RAG strategy)                   │
│  └────────┬─────────┘                                                        │
│           │                                                                  │
│  ┌────────▼─────────┐                                                        │
│  │ HyDE Generation  │ (Generate hypothetical documents)                     │
│  └────────┬─────────┘                                                        │
│           │                                                                  │
│  ┌────────▼─────────┐                                                        │
│  │ Query Expansion  │ (Multi-query variants + keywords)                     │
│  └────────┬─────────┘                                                        │
│           │                                                                  │
│    ┌──────┴──────┬────────────────┐                                         │
│    ▼             ▼                ▼                                         │
│ ┌──────┐   ┌──────────┐    ┌─────────┐                                      │
│ │Lexical│  │Semantic  │    │  Graph  │                                      │
│ │(FTS)  │  │(HNSW)    │    │(Cypher) │                                      │
│ └───┬───┘  └────┬─────┘    └────┬────┘                                      │
│     │           │               │                                           │
│     └───────────┼───────────────┘                                           │
│                 ▼                                                            │
│     ┌─────────────────────┐                                                  │
│     │ Adaptive RRF Fusion │ (Query-aware weight tuning)                     │
│     └──────────┬──────────┘                                                  │
│                ▼                                                             │
│     ┌─────────────────────┐                                                  │
│     │Multi-Stage Reranker │ (Bi-encoder → Cross-encoder → MMR)              │
│     └──────────┬──────────┘                                                  │
│                ▼                                                             │
│     ┌─────────────────────┐                                                  │
│     │Context Compression  │ (Extract relevant passages)                     │
│     └──────────┬──────────┘                                                  │
│                ▼                                                             │
│     ┌─────────────────────┐                                                  │
│     │ Diversity Optimizer │ (MMR + source diversity)                        │
│     └──────────┬──────────┘                                                  │
│                ▼                                                             │
│         Top-K Results                                                        │
└─────────────────────────────────────────────────────────────────────────────┘
```

## 🚀 Quick Start

### 1. Start Infrastructure

```bash
docker compose up -d
```

This starts the default Postgres-only local profile:

- PostgreSQL + pgvector on port **54332**

PuppyGraph remains an optional graph backend. Start it explicitly only when
validating that provider profile:

```bash
docker compose up -d postgres puppygraph
```

### 2. Install Package

```bash
# Using uv (recommended)
uv sync

# Or with pip
pip install -e .
```

### 3. Configure Environment

```bash
cp .env.example .env
# Edit .env with your API keys
```

### 4. Run Pipeline Test

```bash
uv run python scripts/full_pipeline_test.py
```

### 5. Use the Library

```python
from triple_hybrid_rag import get_settings
from triple_hybrid_rag.pipeline import PipelineBuilder

# Build an enhanced RAG pipeline
pipeline = (
    PipelineBuilder()
    .with_hyde()                    # Hypothetical document embeddings
    .with_query_expansion()         # Multi-query generation
    .with_multi_stage_reranking()   # Progressive refinement
    .with_diversity_optimization()  # MMR diversity
    .with_caching()                 # Query result caching
    .with_observability()           # Metrics and tracing
    .build()
)

# Execute query
results = await pipeline.retrieve("What is the refund policy?")
```

## 📦 Project Structure

```
triple-hybrid-rag/
├── src/triple_hybrid_rag/
│   ├── __init__.py           # Package exports
│   ├── config.py             # Pydantic settings (all toggles)
│   ├── types.py              # Data classes
│   ├── capabilities.py       # Feature lifecycle registry
│   ├── observability.py      # OpenTelemetry tracing
│   ├── prometheus_metrics.py # Prometheus metrics registry
│   ├── mcp_adapter.py        # MCP read-only tools adapter
│   ├── tool_validator.py     # Tool validation harness
│   ├── rollback.py           # Feature rollback support
│   ├── core/                 # Core components
│   │   ├── chunker.py        # Hierarchical chunking
│   │   ├── embedder.py       # Multimodal embeddings
│   │   ├── fusion.py         # RRF fusion
│   │   ├── reranker.py       # Reranking
│   │   ├── loop_manager.py   # 24/7 background task scheduler
│   │   └── ...               # Providers, cache, rate limiter
│   ├── retrieval/            # Advanced retrieval
│   │   ├── hyde.py, self_rag.py, agentic_rag.py
│   │   ├── splade.py, diversity.py, caching.py
│   │   ├── strategies.py     # Pluggable strategy pattern
│   │   └── ...               # 20+ retrieval modules
│   ├── pipeline/             # Pipeline orchestration
│   │   ├── builder.py        # Fluent pipeline builder
│   │   └── enhanced_rag.py   # Enhanced RAG pipeline
│   ├── evaluation/           # Evaluation framework
│   │   ├── metrics.py        # RAGAS metrics
│   │   ├── judge.py          # LLM-as-Judge
│   │   └── harness.py        # Test harness
│   ├── analytics/            # Quantitative analytics (Wave 10)
│   │   ├── monte_carlo.py, bayesian.py, evt.py
│   │   ├── hmm.py, game_theory.py, copula.py
│   │   └── ...               # 10 analytics modules
│   ├── graph/                # Knowledge graph (Wave 8)
│   │   ├── backends.py       # Dual-DB graph router
│   │   ├── claim_chains.py   # Disputed fact tracking
│   │   ├── voting.py, cascade_reeval.py
│   │   └── ...               # 20+ graph modules
│   ├── ingestion/            # Document processing
│   │   ├── feed_ingestion.py # RSS/GDELT feed processing
│   │   ├── answer_to_corpus.py # Filing answers back
│   │   └── ...
│   ├── export/               # Vault & wiki export (Wave 12)
│   │   ├── vault_export.py   # Obsidian export
│   │   ├── vault_governance.py # Policy enforcement
│   │   ├── vault_lint.py     # Link/structure linting
│   │   ├── index_log.py      # index.md + log.md
│   │   └── wiki.py           # Code wiki export
│   ├── web/                  # Web intelligence (Wave 11)
│   │   ├── fetcher.py        # Web page extraction
│   │   ├── bluesky_jetstream.py # Social sentiment
│   │   ├── prediction_markets.py # Market data
│   │   └── institutional_monitor.py
│   ├── governance/           # Quality & governance (Wave 14)
│   │   ├── eval_gates.py     # Evaluation gates
│   │   ├── config_governance.py # Config migration
│   │   ├── lint.py, doctor.py, stale_claims.py
│   │   └── ...
│   ├── infrastructure/       # System infrastructure (Wave 14)
│   │   ├── ipc.py            # File-based IPC
│   │   └── docker_runtime.py # Container management
│   ├── memory/               # Memory backends
│   │   ├── selective_forgetting.py
│   │   └── zep_adapter.py
│   └── integration/          # External integrations
│       └── project_oracle.py # Symbiotic reuse
├── tests/                    # Test suite
├── dashboard/                # Web dashboard
│   ├── backend/              # FastAPI API server
│   ├── frontend/             # React + TypeScript UI
│   └── htmx/                 # HTMX server-rendered pages
└── docs/                     # Documentation
    ├── api-reference.md      # Full module & API reference
    └── FEATURE_LEDGER.md     # Canonical feature inventory
```

## ⚙️ Configuration Reference

### Feature Flags

| Variable | Default | Description |
|----------|---------|-------------|
| `RAG_ENABLED` | `true` | Master enable/disable |
| `RAG_LEXICAL_ENABLED` | `true` | BM25/FTS search |
| `RAG_SEMANTIC_ENABLED` | `true` | Vector (HNSW) search |
| `RAG_GRAPH_ENABLED` | `true` | SQL graph search baseline; optional graph providers are separately gated |
| `RAG_RERANK_ENABLED` | `true` | Reranking |

### Phase 2 Enhancements

| Variable | Default | Description |
|----------|---------|-------------|
| `RAG_HYDE_ENABLED` | `false` | Gated HyDE generation |
| `RAG_QUERY_EXPANSION_ENABLED` | `false` | Gated multi-query expansion |
| `RAG_MULTISTAGE_RERANK_ENABLED` | `false` | Gated multi-stage reranking |
| `RAG_DIVERSITY_ENABLED` | `false` | Gated MMR diversity optimization |

### Retrieval Weights

| Variable | Default | Description |
|----------|---------|-------------|
| `RAG_LEXICAL_WEIGHT` | `0.7` | Lexical channel RRF weight |
| `RAG_SEMANTIC_WEIGHT` | `0.8` | Semantic channel RRF weight |
| `RAG_GRAPH_WEIGHT` | `1.0` | Graph channel RRF weight |

## 🔧 API Reference

### Enhanced RAG Pipeline (NEW)

```python
from triple_hybrid_rag.pipeline import EnhancedRAGPipeline, PipelineBuilder

# Using builder pattern
pipeline = (
    PipelineBuilder()
    .with_hyde(model="gpt-4o-mini", num_hypotheticals=1)
    .with_query_expansion(num_variants=3)
    .with_multi_stage_reranking(stages=4)
    .with_diversity_optimization(mmr_lambda=0.7)
    .build()
)

# Execute
results = await pipeline.retrieve(
    query="What is the return policy?",
    top_k=10,
)
```

### HyDE Generator (NEW)

```python
from triple_hybrid_rag.retrieval import HyDEGenerator, HyDEConfig

hyde = HyDEGenerator(
    hyde_config=HyDEConfig(
        enabled=True,
        model="gpt-4o-mini",
        temperature=0.7,
    )
)

result = await hyde.generate("What is machine learning?")
# result.primary_hypothetical contains the generated document
```

### Self-RAG (NEW)

```python
from triple_hybrid_rag.retrieval import SelfRAG, SelfRAGConfig

self_rag = SelfRAG(
    retrieve_fn=my_retrieve,
    generate_fn=my_generate,
    config=SelfRAGConfig(
        max_iterations=3,
        relevance_threshold=0.7,
    )
)

result = await self_rag.retrieve_and_generate("Complex question?")
# Includes relevance scores and reflection steps
```

### Agentic RAG (NEW)

```python
from triple_hybrid_rag.retrieval import AgenticRAG, SearchTool, CalculateTool

agent = AgenticRAG(
    llm_fn=generate,
    tools=[SearchTool(search_fn), CalculateTool()],
)

result = await agent.run("Calculate the total revenue from Q1 data")
# Agent uses tools to answer complex questions
```

### Query Expansion (NEW)

```python
from triple_hybrid_rag.retrieval import QueryExpander, QueryExpansionConfig

expander = QueryExpander(
    expansion_config=QueryExpansionConfig(
        num_query_variants=3,
        prf_enabled=True,
    )
)

expanded = await expander.expand("What is RAG?")
# expanded.all_queries contains original + variants
```

### Diversity Optimizer (NEW)

```python
from triple_hybrid_rag.retrieval import DiversityOptimizer, DiversityConfig

optimizer = DiversityOptimizer(
    config=DiversityConfig(
        mmr_lambda=0.7,
        max_per_document=3,
    )
)

result = optimizer.optimize(results, top_k=10)
# result.results contains diversified results
```

### Multimodal Retriever (NEW)

```python
from triple_hybrid_rag.retrieval import MultimodalRetriever, ModalityType

retriever = MultimodalRetriever(text_embed_fn=embed)

# Add content of different types
retriever.add_content("Python is great", ModalityType.TEXT, "doc_1")
retriever.add_content(table_data, ModalityType.TABLE, "table_1")
retriever.add_content(code_snippet, ModalityType.CODE, "code_1")

# Retrieve across modalities
results = retriever.retrieve("Python features", top_k=10)
```

## 📊 Performance

### Benchmark posture

Performance numbers depend on the selected provider, model, hardware, corpus, and
feature gates. This Beta does not publish historical local measurements as release
guarantees. Use the evaluation harness and the deployment-specific observability
surface to produce comparable evidence for a concrete profile.

### Pipeline stages

```
Stage 1: Chunking
Stage 2: Embedding
Stage 3: NER (provider-dependent)
Stage 4: Document/entity storage (database-dependent)
Stage 5: Lexical, semantic, and graph retrieval
Stage 6: RRF fusion
Stage 7: Optional gated retrieval enhancements
Stage 8: Optional reranking and diversity
```

## 🖥️ Web Dashboard

A full-featured web dashboard for managing the RAG pipeline visually.

### Features

- **📊 Metrics Dashboard**: Real-time stats, feature toggles, job monitoring
- **⚙️ Configuration Panel**: Edit 54+ parameters by category, save to `.env`
- **📁 File Ingestion**: Drag-drop upload with stage progress tracking
- **🔍 Query Interface**: Triple-hybrid search with score breakdown
- **🗃️ Database Browser**: Document management with delete/download
- **🔗 Graph Viewer**: Tenant graph exploration; PuppyGraph Web UI embedding is optional-provider only

### Quick Start

```bash
# 1. Start backend (port 8009)
uv run python -m dashboard.backend.main

# 2. Start frontend (port 5173)
cd dashboard/frontend
npm install && npm run dev

# 3. Open http://localhost:5173
```

### Supported File Formats

- **Documents**: PDF, DOCX, DOC, XLSX, XLS, CSV, TXT, MD
- **Images**: PNG, JPG, JPEG, WEBP, TIFF, TIF, BMP

### API Endpoints

| Endpoint | Description |
|----------|-------------|
| `GET /api/health` | Health check |
| `GET/POST /api/config` | Configuration management |
| `POST /api/ingest/upload` | File upload |
| `GET /api/ingest/status/{id}` | Ingestion progress |
| `POST /api/retrieve` | Triple-hybrid search |
| `GET /api/database/stats` | Database statistics |
| `DELETE /api/database/documents/{id}` | Delete with cascade |
| `GET /api/documents/{id}/download` | Download original file |

📖 See [Dashboard README](dashboard/README.md) for full documentation.

## 📚 Documentation

- [API Reference](docs/api-reference.md) — Full Python module and dashboard API reference
- [Feature Ledger](docs/FEATURE_LEDGER.md) — Canonical feature inventory with status tracking
- [Dashboard Guide](dashboard/README.md) — Web dashboard setup and API reference
- [Enhancement Guide](docs/ENHANCEMENT_GUIDE.md) — Detailed feature documentation
- [Architecture](docs/ARCHITECTURE.md) — System design
- [Benchmark Results](docs/BENCHMARK_RESULTS.md) — Performance data
- [Optimization Report](docs/OPTIMIZATION_REPORT.md) — Optimization details

## 🧪 Testing

```bash
# Run all tests
uv run pytest tests/ -v

# Run specific phase tests
uv run pytest tests/test_p1_enhancements.py -v  # Phase 1
uv run pytest tests/test_p2_enhancements.py -v  # Phase 2
uv run pytest tests/test_p3_enhancements.py -v  # Phase 3
uv run pytest tests/test_p4_pipeline.py -v      # Phase 4
uv run pytest tests/test_p5_advanced_rag.py -v  # Phase 5
uv run pytest tests/test_p6_multimodal_agentic.py -v  # Phase 6

# Run E2E pipeline test
uv run python scripts/full_pipeline_test.py
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Run tests: `uv run pytest`
5. Submit a pull request

## 📄 License

MIT License - see LICENSE file for details.

## 🙏 Acknowledgments

Built on these excellent technologies:

- [pgvector](https://github.com/pgvector/pgvector) - Vector similarity for PostgreSQL
- [PuppyGraph](https://www.puppygraph.com/) - Graph layer over relational databases
- [Qwen3-VL](https://github.com/QwenLM/Qwen-VL) - Multimodal embeddings and vision
- [tiktoken](https://github.com/openai/tiktoken) - Token counting

Inspired by research:

- [HyDE](https://arxiv.org/abs/2212.10496) - Hypothetical Document Embeddings
- [Self-RAG](https://arxiv.org/abs/2310.11511) - Self-Reflective RAG
- [RAG-Fusion](https://arxiv.org/abs/2402.03367) - Multi-query fusion
- [RAGAS](https://arxiv.org/abs/2309.15217) - RAG Assessment
