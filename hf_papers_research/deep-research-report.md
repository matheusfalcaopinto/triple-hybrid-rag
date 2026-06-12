# Building a Production-Ready Agentic Graph RAG Harness as a Service

## Executive summary

The strongest conclusion from the current landscape is that the “ultimate” production-ready agentic Graph RAG SaaS should **not** be built around a single framework. The best systems are layered: a document-intelligence ingestion plane, a vector retrieval plane, a graph intelligence plane, a temporal memory plane, and an agent runtime governed by durable workflows, traceability, and strict tenant isolation. The most useful open-source reference points today are GraphRAG for corpus-to-graph design and community summaries, Neo4j GraphRAG for production graph-native retrieval and KG construction, LlamaIndex and Haystack for ingestion/runtime composition, Graphiti for temporal graph memory, and Docling for high-fidelity local parsing. Importantly, the GraphRAG repository itself says the code is a demonstration rather than an officially supported Microsoft offering, and explicitly warns that indexing can be expensive. citeturn17view0turn18search0turn20view4turn20view0turn21view1turn28view0turn26view0

For an OSS-first build, the highest-confidence default stack is: **Docling** for parsing, **PaddleOCR** or a commercial OCR fallback for scanned/image PDFs, **OpenAI** embeddings or **BAAI** BGE-M3 depending openness and multilingual requirements, **Qdrant** or **Weaviate** for the vector plane, **Neo4j** for the graph plane, **Graphiti** or **Mem0** for long-term/temporal memory, **Cohere** or an OSS reranker for second-stage ranking, **LangGraph** or the **OpenAI** Agents SDK for runtime orchestration, **Temporal** for durable background workflows, and **OpenFGA** plus PostgreSQL RLS, OpenTelemetry, and Langfuse for governance and observability. This stack is modular enough for SaaS, but cohesive enough to operate at low latency. citeturn26view0turn26view5turn29view0turn29view1turn30view3turn30view4turn24view0turn24view1turn24view3turn24view4turn20view4turn28view0turn27search10turn30view0turn15search14turn29view3turn29view4turn8search5turn33search2turn33search0turn33search3turn7search11

If you are willing to buy components, spend money **first** on document parsing/OCR and reranking, not on the orchestration plane. The most leverage usually comes from Mistral OCR, Azure Document Intelligence, Google Document AI/Gemini layout parsing, LlamaParse, and Cohere Rerank; Pinecone is attractive if you want a managed vector search layer, and Zep is attractive if you specifically want managed temporal context graphs for agent memory. None of those products eliminates the need for provenance, schema governance, evaluation, or tenant isolation. citeturn31view0turn31view1turn31view2turn31view3turn32search7turn30view0turn24view5turn27search5turn27search17

The architectural rule that matters most is **provenance-first design**: every chunk, embedding, extracted entity, relation, graph edge, summary, and generated answer must point back to its source episode or document span. Graphiti’s episodes/entities/facts model is particularly strong here, while GraphRAG’s community summaries are best treated as **derived read models**, not as the system of record. citeturn28view0turn17view0turn15search12

## Landscape and platform choices

### Open-source projects worth building on

| Project | Steward | License | Practical maturity | Where it fits best | Main limitations | Primary sources |
|---|---|---:|---|---|---|---|
| GraphRAG | entity["company","Microsoft","software company"] | MIT | Research-mature, production-cautious | Best reference for corpus-to-graph indexing, community summaries, and broad synthesis over private corpora | Repo is explicitly a demo, not an officially supported product; indexing cost can be high | citeturn17view0turn18search0turn15search12 |
| Neo4j GraphRAG for Python | entity["company","Neo4j","graph database company"] | Apache 2.0 | Production-oriented | Strongest first-party graph-native retrievers, KG builder, PDF/text ingestion, and integration with external vector DBs | Best if you are committed to Neo4j and usually APOC; less portable than pure abstraction layers | citeturn20view3turn20view4turn32search3 |
| LlamaIndex OSS | entity["company","LlamaIndex","ai software company"] | MIT | Production-capable framework | Best for ingestion pipelines, transformation caching, doc management, and property-graph extraction | Very flexible, which means more assembly and governance work | citeturn6search0turn20view0turn20view1turn20view2 |
| Haystack | entity["company","deepset","ai search company"] | Apache 2.0 | Mature | Transparent pipeline composition, agents, evaluation, retrievers, routers, tools | Graph layer is less opinionated than graph-native stacks | citeturn6search1turn6search5turn21view0turn21view1turn21view2 |
| LangGraph | entity["company","LangChain","ai software company"] | MIT | Mature for orchestration | Excellent control plane for long-running, stateful, human-in-the-loop agents | Not a full ingestion/search/KG platform by itself | citeturn15search2turn15search6turn15search14 |
| Graphiti | entity["company","Zep","ai memory company"] | Apache 2.0 | Fast-moving, high-potential | Best OSS temporal context graph and provenance-aware agent memory layer | Rapid change; surrounding control plane is your responsibility | citeturn28view0turn27search4 |
| Docling | entity["company","IBM","technology company"] / entity["organization","LF AI & Data Foundation","open source foundation"] | MIT | Mature and fast-moving | Best OSS parser for local execution, advanced PDF understanding, OCR, and broad integrations | Parsing layer only; you still need indexing, retrieval, and serving planes | citeturn26view0turn26view1 |
| LightRAG | HKUDS | MIT | Fast-moving | Useful as an integrated Graph RAG server/WebUI reference with graph exploration and mixed retrieval | Less modular than a layered SaaS; recommends large models and stronger query-time models for best results | citeturn16view0turn18search1 |

The memory-specific open-source layer is increasingly split between **Graphiti**, which is deeply graph-native and temporal, and **Mem0**, which is easier to bolt onto existing assistants and now explicitly supports hybrid search and entity linking in its newer OSS memory algorithm. For a corpus-centric Graph RAG SaaS, Graphiti is the better fit; for lighter-weight user/session/agent memory, Mem0 is easier to adopt. citeturn28view0turn27search10turn27search7turn27search3turn27search6

### Commercial products worth buying selectively

| Product | Vendor | Type | Best use | Main strengths | Main tradeoffs | Primary sources |
|---|---|---|---|---|---|---|
| Mistral OCR | entity["company","Mistral AI","ai company"] | OCR / document understanding API | Hard PDFs, tables, math, multilingual/scanned docs | Ordered multimodal extraction, doc-as-prompt, structured output, selective self-host option | Benchmarks are vendor-reported; on-prem access is selective, not fully self-serve | citeturn31view0turn31view4 |
| Azure Document Intelligence | Microsoft | OCR / layout / IDP | Enterprise OCR with cloud or container deployment | Mature OCR + layout extraction, container support for on-prem/edge, strong document structure output | Current v4.0 container support is limited to Read and Layout | citeturn31view1turn31view3turn22search4 |
| Google Document AI + Gemini layout parser | entity["company","Google","technology company"] | OCR / layout tree / chunking | Context-aware parsing for Search/RAG pipelines | Preserves heading-tree context, verbalizes visual elements, region-aware processing options | Region and processor support vary by processor/version | citeturn31view2turn22search2turn22search10 |
| LlamaParse | LlamaIndex | Agentic OCR / parsing SaaS | Fastest time-to-value for modern parsing APIs | One SDK/API across parse/extract/classify/split/index; designed for document agents | Proprietary dependency and sovereignty tradeoff | citeturn32search7turn13search7 |
| Pinecone | entity["company","Pinecone","vector database company"] | Managed vector DB | Managed, multitenant vector serving | One namespace per tenant, serverless autoscaling, integrated hybrid/rerank options | Vector-only plane; graph and memory still separate concerns | citeturn24view5turn13search1 |
| Cohere Rerank | entity["company","Cohere","ai company"] | Reranking API | Second-stage ranker for RAG and agentic search | Multilingual, JSON-aware, fast/pro variants, 32k context in v4 | Adds latency and cost as another online hop | citeturn30view0turn30view1 |
| Zep | Zep | Managed temporal memory/context graph | Managed agent memory and user-context assembly | Temporal knowledge graph, unified context graph, managed retrieval and assembly | Optimized for memory/context engineering more than full corpus ingestion/search | citeturn27search5turn27search17turn28view0 |
| Bedrock Knowledge Bases with Neptune graph support | entity["company","Amazon Web Services","cloud provider"] | Managed GraphRAG | Fastest AWS-native path to GraphRAG | Managed vector + graph path, Neptune integration, rapid adoption inside AWS | Strong provider lock-in and lower portability | citeturn5search3turn5search15 |

The right buying pattern is **componentized procurement** rather than full-stack procurement. In practice, document parsing/OCR and reranking are the two places where managed services usually produce the highest return on engineering time, while graph governance, provenance, multi-tenancy, and agent control loops remain application-specific and are better owned by your platform team. citeturn31view0turn31view1turn31view2turn30view0turn29view3

## Platform blueprint and data model

A production Graph RAG harness should separate **cold-path indexing** from **hot-path serving**. Indexing is where parsing, OCR, chunking, embeddings, entity/relation extraction, resolution, graph writes, and summary materialization happen. Serving is where query planning, hybrid retrieval, reranking, graph traversal, memory lookup, context packing, and answer generation happen. GraphRAG itself warns that indexing is expensive, while Graphiti is explicitly designed for incremental graph updates, and LlamaIndex’s ingestion pipeline already treats transformations and caching as first-class concerns. citeturn17view0turn28view0turn20view0

### Required components and interfaces

| Layer | What it must do | Recommended default | Interface contract |
|---|---|---|---|
| Upload and receipts | Accept files, assign tenant-scoped IDs, checksum, versioning, MIME/type detection, dedupe | Object storage + metadata DB + async job queue | `CreateDocument -> {doc_id, tenant_id, version, checksum, status}` |
| OCR and parsing | Handle born-digital PDFs, scanned/image PDFs, tables, figures, headings, reading order, multilingual text | Docling first; premium fallback for difficult pages; OCR escalation only when needed | `ParseDocument -> {pages[], layout_tree, artifacts, parser, parser_version, confidence}` |
| Normalization and chunking | Produce stable, layout-aware chunks and chunk families | Semantic chunks with heading ancestry plus atomic table/figure chunks | `ChunkDocument -> {chunks[], families[], spans[]}` |
| Embeddings | Batch, cache, version, and re-embed on migrations | One embedders service with model registry and dimension policy | `Embed(owner_refs[], model, dims) -> embedding_ids[]` |
| Vector search | Dense, sparse, metadata-filtered, and hybrid candidate generation | Qdrant or Weaviate for most SaaS builds | `SearchVectors(query, tenant, filters, k) -> candidates[]` |
| Graph intelligence | Entity/relation writes, path search, similarity, communities, provenance-aware reads | Neo4j for graph plane; Graphiti for temporal memory plane | `SearchGraph(intent, seeds, depth) -> subgraph` |
| Reranking | Re-score fused candidates against raw query | Cohere or strong OSS cross-encoder | `Rerank(query, candidates[]) -> ranked_candidates[]` |
| Agent runtime | Query planning, tool use, explainability, human review, handoffs | LangGraph or OpenAI Agents SDK | `RunQueryPlan(plan, context) -> answer, trace` |
| Governance | AuthN, fine-grained authZ, tenant isolation, deletion propagation | OpenFGA + Postgres RLS + per-store tenant scopes | `Check(subject, relation, resource) -> allow/deny` |
| Observability and evaluation | Traces, costs, latency, grounding, regression detection | OpenTelemetry Collector + Langfuse + eval runners | `RecordRun(trace, scores, cost)` |

The role of the graph layer should be stricter than in many prototype RAG systems. It should **not** be a bag of triples. It should be a property graph with temporal validity, typed relations, provenance, and the ability to materialize graph communities or user/context summaries as read-optimized views. Graphiti’s entities/facts/episodes model is a strong blueprint for the memory plane, while Neo4j GraphRAG and LlamaIndex’s property graph extraction patterns are stronger blueprints for the corpus graph plane. citeturn28view0turn20view4turn20view1

### Reference architecture

The architecture below reflects the most robust production split: asynchronous indexing on the left, synchronous retrieval-and-answer on the right. The separation is consistent with GraphRAG’s offline cost profile, Graphiti’s incremental writes, durable execution for workflows, and stateful agent runtimes. citeturn17view0turn28view0turn8search5turn15search14turn29view3

```mermaid
flowchart LR
    subgraph Ingestion
        A[Upload API] --> B[Object Storage]
        A --> C[Metadata DB]
        A --> D[Workflow Engine]
        D --> E[Parser/OCR Workers]
        E --> F[Layout Tree]
        F --> G[Chunker]
        G --> H[Embedding Service]
        G --> I[Entity/Relation Extractors]
        I --> J[Resolver + Canonicalizer]
        H --> K[Vector DB]
        J --> L[Graph DB]
        G --> M[Provenance Store]
        J --> N[Community/Summary Materializer]
    end

    subgraph Serving
        O[Query API] --> P[AuthZ + Tenant Context]
        P --> Q[Query Planner]
        Q --> R[Dense/Sparse Search]
        Q --> S[Graph Search]
        Q --> T[Memory Search]
        R --> U[Reranker]
        S --> U
        T --> U
        U --> V[Context Assembler]
        V --> W[Agent Runtime]
        W --> X[Answer + Citations + Explainability]
    end

    K --> R
    L --> S
    M --> V
    N --> S
```

### Core data schemas

| Object | Required fields | Why it exists |
|---|---|---|
| `document` | `doc_id`, `tenant_id`, `source_uri`, `checksum`, `mime_type`, `language`, `version`, `created_at`, `status`, `access_policy_id` | System of record for uploaded artifacts |
| `page_artifact` | `doc_id`, `page_no`, `parser`, `ocr_engine`, `layout_json`, `ocr_confidence`, `bbox_map` | Stores page-level parse/OCR outputs and layout evidence |
| `chunk` | `chunk_id`, `doc_id`, `tenant_id`, `page_range`, `heading_path`, `family`, `text`, `span_offsets`, `token_count`, `hash` | Stable retrieval unit, with layout ancestry and family type |
| `embedding` | `embedding_id`, `owner_type`, `owner_id`, `tenant_id`, `model_id`, `dimensions`, `normalized`, `created_at` | Versioned retrieval vector with re-embedding support |
| `entity` | `entity_id`, `tenant_id`, `canonical_name`, `aliases[]`, `entity_type`, `summary`, `confidence`, `valid_from`, `valid_to` | Canonical graph node with temporal validity |
| `relation` | `relation_id`, `tenant_id`, `subject_id`, `predicate`, `object_id`, `qualifiers`, `confidence`, `valid_from`, `valid_to` | Edge with confidence and temporal window |
| `episode` | `episode_id`, `tenant_id`, `source_kind`, `source_ref`, `raw_payload_ref`, `ingested_at`, `pipeline_run_id` | Provenance anchor; every fact must trace back here |
| `evidence_link` | `evidence_id`, `owner_type`, `owner_id`, `chunk_id`, `span_offsets`, `weight`, `extractor_id` | Makes every KG fact and answer explainable |
| `access_policy` | `policy_id`, `tenant_id`, `resource_type`, `resource_id`, `subject`, `relation`, `constraints` | Decouples data objects from authorization logic |

The schema choice that most improves future migrations is to keep **embeddings, entities, relations, and summaries versioned independently**. That allows you to replace an embedding model without invalidating entity IDs, or to swap extraction prompts/models without re-uploading documents. LlamaIndex’s document hashing/upsert pattern and OpenAI’s embedding dimension controls both support this style of model/version decoupling. citeturn20view2turn29view0

## Algorithms and retrieval strategy

### Recommended defaults by stage

| Stage | Recommended default | Why this is the best default | Strong alternatives | Important cautions | Primary sources |
|---|---|---|---|---|---|
| OCR and parsing | Docling first; escalate hard pages to Mistral OCR, Azure DI, or Gemini layout parser | Best balance of sovereignty, fidelity, and cost control; local-first but capable of premium fallback | Unstructured `hi_res`, Marker, LlamaParse | Marker uses GPL code and special commercial terms; premium OCR should be an escalation path, not the default for every page | citeturn26view0turn31view0turn31view1turn31view2turn26view3turn26view4turn32search7 |
| Chunking | Layout-aware semantic chunking with heading ancestry; tables/figures as atomic chunks | Preserves structure that standard OCR destroys; improves downstream retrieval and explanation | Parser-native chunkers from Google or LlamaIndex workflows | Do not flatten tables and figures into long prose | citeturn31view2turn20view0turn26view0 |
| Embeddings | OpenAI `text-embedding-3-large` for quality-first SaaS; BGE-M3 for OSS/hybrid/multilingual builds | `text-embedding-3-large` is strong and tunable via dimensions; BGE-M3 covers dense+sparse+multi-vector and 100+ languages | `text-embedding-3-small` for lower cost; domain-tuned models if you have labeled data | Embedding model choice is a migration boundary; bake model IDs and dimensions into metadata | citeturn29view0turn29view1turn30view3turn30view4 |
| First-stage retrieval | Dense + sparse + metadata filters + graph seed lookup, fused by RRF | Hybrid retrieval is consistently the best production default for enterprise corpora | Dense-only if corpus is tiny and clean | Dense-only underperforms on identifiers, codes, exact strings, and narrow keywords | citeturn24view0turn24view1turn24view2turn30view3 |
| Reranking | Cohere `rerank-v4.0-fast` online; `pro` for quality-sensitive paths | Strong multilingual reranking, JSON-aware, quality/latency tiering | OSS cross-encoders; Jina-class rerankers; BGE rerankers | Reranking adds cost and latency; cap candidate sets aggressively | citeturn30view0turn30view1turn30view2turn16view0 |
| Entity and relation extraction | Schema-guided, structured-output LLM extraction plus deterministic post-processing | Best production behavior comes from strongly typed extraction, not open-ended prompting | spaCy/classical NER as recall helper; regex and dictionaries for IDs/codes | Treat extracted facts as candidates until canonicalized and corroborated | citeturn20view1turn20view3turn28view0 |
| Graph construction | Property graph with typed nodes/edges, validity windows, and provenance links | Makes hidden-connection discovery and historical explainability possible | Triple stores for simpler domains | Flat triples are too weak for SaaS-grade explainability and lifecycle management | citeturn28view0turn20view4turn5search4 |
| Memory | Temporal context graph for user/session/agent facts | Best for evolving agent state and contradiction handling | Mem0 for simpler persistent memory | Keep corpus graph and user-memory graph logically separate even if they share infra | citeturn28view0turn27search10turn27search13 |
| Agent orchestration | LangGraph if you want maximum control; OpenAI Agents SDK if you want server-owned orchestration semantics and tool/handoff primitives | Both are mature enough for serious production work; choice depends on control-plane preferences | Haystack Agent for explicit component pipelines | Do not let the agent directly own your storage invariants; keep a query planner between user and tools | citeturn15search14turn29view3turn29view4turn21view0 |

### Retrieval and discovery algorithm

The best online retrieval path for this product is a **multi-stage planner**, not a single retriever:

1. **Intent routing**: classify the request as lookup, synthesis, discovery, troubleshooting, or personalized memory search.  
2. **Query expansion**: generate sparse terms, entity hypotheses, and structured filters.  
3. **Candidate generation**: run dense search, sparse/keyword search, and graph seed lookup in parallel.  
4. **Fusion**: combine candidate lists with RRF or weighted fusion.  
5. **Reranking**: cross-encoder rerank top 30–100 candidates.  
6. **Graph expansion**: for entity-heavy queries, expand a bounded k-hop subgraph or run shortest-path / similarity search from the best seeds.  
7. **Context packing**: deduplicate, collapse near-clones, carry forward headings and provenance spans, then pack by token budget.  
8. **Answering**: only now invoke the final synthesis model, with citations and an evidence graph. citeturn24view0turn24view1turn24view2turn30view0turn5search1turn5search5turn28view0

For **hidden-connection discovery**, use graph algorithms as first-class product features rather than internal implementation details. Shortest paths and k-shortest paths are ideal for “how are these concepts connected?”; similarity algorithms are ideal for “what else looks structurally related?”; graph communities plus summary generation are ideal for “what are the latent themes in this document set?” Neo4j GDS exposes pathfinding and similarity algorithms directly, and GraphRAG’s community summarization is a strong pattern for topic-neighborhood read models. citeturn5search1turn5search5turn15search12turn18search0

For **new knowledge generation**, use a promotion ladder instead of direct writes into the canonical graph:

- extract candidate facts,
- canonicalize entities,
- resolve duplicates/conflicts,
- require multi-source corroboration or human review for high-impact relations,
- only then promote into the canonical graph,
- materialize summary/community/read tables asynchronously.

That is the safest way to combine LLM extraction with production governance. Graphiti’s fact invalidation and episodes model, and Neo4j GraphRAG’s schema-aware KG pipeline, both support this philosophy far better than direct “LLM writes triples” patterns. citeturn28view0turn20view3

## Reference stacks and operations

### Reference stacks

| Stack | When to choose it | Recommended components | Recommended latency envelope | Cost / lock-in profile |
|---|---|---|---|---|
| OSS-first multicloud SaaS | You want portability, deep control, and moderate infrastructure ops | Docling + PaddleOCR; LlamaIndex or Haystack; Qdrant or Weaviate; Neo4j; Graphiti/Mem0; LangGraph; Temporal; OpenFGA; OTel + Langfuse | Simple QA p95: 1.5–3s; graph-intensive QA p95: 3–6s | Medium infra cost, low vendor lock-in |
| Mixed managed performance stack | You need fastest time-to-market and can tolerate vendor dependencies | LlamaParse or Mistral/Azure/Google OCR; Pinecone; Neo4j Aura or Zep; Cohere Rerank; OpenAI Agents SDK; managed workflow/orchestration | Simple QA p95: 1–2.5s; graph-intensive QA p95: 2–5s | Higher API cost, highest delivery speed, higher lock-in |
| Sovereign / air-gapped stack | You must keep data in your network or customer VPC/on-prem | Docling + PaddleOCR + selective local OCR/LLM stack; BGE-M3; Qdrant/pgvector; Neo4j Enterprise or Kuzu/FalkorDB/Neptune depending environment; LangGraph; Temporal or self-hosted orchestration; OpenFGA | Highly hardware-dependent; expect 2–6s p95 unless you provision strong accelerators | Highest platform effort, best data control |

These stack recommendations follow directly from the capabilities and deployment models exposed by Docling, Azure DI containers, Mistral selective self-hosting, vector-store multi-tenancy models, Graphiti backend options, and workflow/autoscaling tools like Temporal, HPA, and KEDA. citeturn26view0turn31view3turn31view4turn24view3turn24view4turn24view5turn28view0turn8search5turn8search0turn8search1

### Deployment pattern

Kubernetes is the safest default deployment substrate because it cleanly separates stateful and stateless planes, supports HPA for request-driven scale, KEDA for event-driven scale, and works well with OTel sidecars/collectors. Use a workflow engine such as Temporal for durable ingestion, re-indexing, and repair flows; use the agent runtime only for the synchronous user path. citeturn8search0turn8search1turn8search5turn33search3turn33search15

```mermaid
flowchart TB
    subgraph ControlPlane
        A[API Gateway]
        B[AuthN/AuthZ]
        C[Workflow Engine]
        D[Config + Secrets]
        E[Observability]
    end

    subgraph HotPath
        F[Query Planner]
        G[Vector Search]
        H[Graph Search]
        I[Rerank]
        J[Agent Runtime]
        K[Response Stream]
    end

    subgraph ColdPath
        L[Parser/OCR Workers]
        M[Chunk/Embed Workers]
        N[KG Extract/Resolve Workers]
        O[Summary Materializer]
    end

    subgraph State
        P[(Postgres Metadata)]
        Q[(Object Storage)]
        R[(Vector DB)]
        S[(Graph DB)]
        T[(Trace/Eval Store)]
    end

    A --> B --> F
    F --> G --> I
    F --> H --> I
    I --> J --> K

    A --> C
    C --> L --> M --> N --> O
    L --> Q
    M --> R
    N --> S
    O --> S
    L --> P
    M --> P
    N --> P

    E --> T
    F --> E
    J --> E
    C --> E
```

### Multi-tenancy, security, and compliance posture

At the storage level, tenant isolation should be enforced **in every plane**: tenant-scoped namespaces or shards in the vector DB, tenant-scoped database constraints and row policies in Postgres, and tenant-scoped graph partitions or databases for graph data. Weaviate stores each tenant on a separate shard, Qdrant now supports tiered multitenancy with dedicated shard promotion, and Pinecone recommends one namespace per tenant. PostgreSQL RLS then becomes the last defensive boundary for metadata and audit tables, while OpenFGA provides relationship-based authorization for documents, collections, assistants, teams, and graph views. citeturn24view4turn24view3turn24view5turn33search0turn33search2turn33search6turn33search14

For privacy-sensitive deployments, prefer local or containerized parsing whenever possible. Docling explicitly supports local execution and air-gapped use. Azure DI supports container deployment, and Mistral OCR offers selective self-hosting for high-sensitivity environments. That combination gives you a practical escalation ladder: local-first parsing for routine workloads, and premium/self-hosted OCR only for the small fraction of pages that need it. citeturn26view0turn31view3turn31view4

Operationally, the observability stack should emit **three correlated signals** for every run: system traces/metrics/logs through OpenTelemetry, LLM-native traces and eval scores through Langfuse, and product metrics such as answer acceptance, citation clicks, and correction feedback into your application warehouse. The OTel Collector is the cleanest vendor-neutral ingestion point for telemetry pipelines, and Langfuse is already purpose-built for prompt/version/eval observability. citeturn33search3turn33search11turn33search15turn7search11turn7search19

## APIs, evaluation, and developer experience

A good developer experience for this service should look like a **single, consistent domain API** even if multiple retrieval systems sit behind it. The best patterns here come from LightRAG’s server/WebUI, Graphiti’s FastAPI service and MCP server, LlamaIndex’s one-SDK ingestion platform, and the OpenAI Agents SDK’s explicit separation of tools, handoffs, results, and orchestration. citeturn16view0turn28view0turn32search7turn29view3turn29view4

### Sample API surface

```yaml
openapi: 3.1.0
info:
  title: Graph RAG Harness API
  version: 1.0.0

servers:
  - url: https://api.example.com

paths:
  /v1/documents:
    post:
      summary: Upload a document
      requestBody:
        required: true
        content:
          multipart/form-data:
            schema:
              type: object
              required: [file, tenant_id]
              properties:
                file:
                  type: string
                  format: binary
                tenant_id:
                  type: string
                source_uri:
                  type: string
                labels:
                  type: object
      responses:
        "202":
          description: Accepted
  /v1/documents/{doc_id}:
    get:
      summary: Get document metadata and indexing status
      responses:
        "200":
          description: Document status
  /v1/query:
    post:
      summary: Query the corpus
      requestBody:
        required: true
        content:
          application/json:
            schema:
              type: object
              required: [tenant_id, query]
              properties:
                tenant_id: { type: string }
                query: { type: string }
                mode:
                  type: string
                  enum: [search, qa, discover, troubleshoot, memory]
                filters: { type: object }
                explain: { type: boolean, default: false }
                max_latency_ms: { type: integer }
      responses:
        "200":
          description: Answer with evidence, citations, and trace
  /v1/graphs/entities/{entity_id}:
    get:
      summary: Fetch entity profile and neighborhood
      responses:
        "200":
          description: Entity and subgraph
  /v1/feedback:
    post:
      summary: Submit user feedback on an answer, citation, entity, or relation
      responses:
        "204":
          description: Recorded
```

The most important non-functional API choice is that `/v1/query` should return not just an answer, but also a **trace ID, retrieved evidence, rerank scores, graph paths, and cited source spans** whenever `explain=true`. That single endpoint turns a black-box answerer into a debuggable SaaS platform. citeturn28view0turn16view0turn29view3

### Evaluation metrics and benchmark suite

OpenAI’s model-selection guidance is the right starting point: set an accuracy target first, build an evaluation dataset around that target, optimize for accuracy first, and only then optimize for latency and cost. For this specific product, evaluation must span parsing, retrieval, graph quality, generation, and system operations. citeturn29view2turn11search3

| Stage | What to measure | Good benchmark / tool choices | What to gate in CI/CD | Primary sources |
|---|---|---|---|---|
| OCR / parsing | CER/WER, table fidelity, heading/tree preservation, figure capture | DocVQA + internal gold docs | No regression on scanned PDFs and complex layouts | citeturn9search2turn9search14 |
| Retrieval | Recall@k, nDCG@10, MRR, hit rate by filter/query type | BEIR, LoTTE, internal qrels | Dense+sparse fusion must beat dense-only | citeturn9search0turn9search1turn9search12 |
| Multi-hop / graph QA | Supporting-fact recall, path precision, answer accuracy | HotpotQA + internal graph QA sets | Graph path retrieval must improve broad synthesis and connection-finding | citeturn10search10turn10search2 |
| Entity/relation extraction | Entity precision/recall, relation F1, merge precision, contradiction precision | DocIE + audited internal IE set | Candidate facts must not auto-promote without confidence/provenance thresholds | citeturn9search15turn28view0 |
| Generation | Faithfulness, context precision, answer relevance, groundedness | Ragas, DeepEval, TruLens, Haystack evaluators, OpenAI evals | Every release must pass grounding and answer quality thresholds | citeturn11search0turn11search4turn11search1turn11search5turn11search2turn11search3turn21view1 |
| System ops | p50/p95 latency, queue lag, parse failure rate, tokens/query, cost/query | OTel + Langfuse + warehouse metrics | SLO and cost guardrails must block rollouts | citeturn33search3turn7search11 |

The most important practical evaluation rule is to keep **two evaluation sets** in parallel: a public benchmark suite for general regressions, and a private domain-specific suite made from your own real documents, user intents, and failure cases. Public benchmarks tell you whether the stack is generally competent; only your internal suite tells you whether the SaaS is good at your customers’ work. citeturn9search0turn9search1turn9search2turn10search10turn29view2

## Roadmap, licensing, and risks

### Prioritized implementation roadmap

The most realistic delivery plan is incremental. A small team can reach a credible production baseline in roughly six months if it resists the temptation to ship every advanced graph feature first.

| Milestone | Scope | Estimated effort | Main risks |
|---|---|---:|---|
| Foundation | Upload API, tenant model, metadata DB, object storage, tracing, authN/authZ skeleton, basic query API | 4–6 weeks | Data model churn, weak tenant boundaries |
| Ingestion and search baseline | Doc parsing, OCR fallback, layout-aware chunking, embeddings, hybrid vector search, reranker, explainability basics | 6–8 weeks | Poor parser fidelity, high token/storage cost |
| Graph intelligence | Entity/relation extraction, canonicalization, provenance links, graph DB, graph browse/explain views, hidden-connection queries | 6–8 weeks | Ontology drift, merger errors, extraction hallucinations |
| Agent runtime | Query planner, tool routing, handoffs, memory lookup, human review queues, feedback API | 4–6 weeks | Tool misuse, latency blowup, prompt-injection paths |
| Hardening | Benchmark suite, canary deploys, backfills/reindex, backups, DR, billing, SLOs, on-prem packaging | 6–10 weeks | Operational debt, migration pain, compliance gaps |

A practical team shape is **1 platform lead, 2 backend/search engineers, 1 ML/NLP engineer, 1 data/platform engineer, and 0.5–1 frontend engineer** for graph/explainability UI. If you have to compress scope, compress **agent autonomy**, not provenance or evaluation. The platform becomes much easier to trust if the graph and evidence are right before the agent becomes ambitious. citeturn29view2turn11search3turn21view1

### Licensing implications

The safest licensing posture for a SaaS core is to prefer **permissive licenses** for the infrastructure and framework layers: MIT, Apache 2.0, and BSD-style licenses dominate the strongest current OSS options, including GraphRAG, LlamaIndex, LangGraph, Haystack, Graphiti, Docling, Qdrant, Weaviate, and Neo4j GraphRAG for Python. citeturn17view0turn6search0turn15search2turn6search1turn28view0turn26view1turn14search4turn14search1turn32search3

The main exception in the parsing layer is Marker, whose code is GPL-3.0 and whose model/commercial terms are explicitly distinct, with broader commercial licensing handled separately. That makes Marker valuable for experiments and selective deployments, but it should not be the casual default in a commercial product without counsel review. Likewise, Neo4j Community Edition is GPLv3 while Neo4j Enterprise is commercial, so packaging or distributing on-prem/customer-managed editions requires more deliberate legal review than a pure permissive-only stack. citeturn26view4turn14search14turn14search22turn14search10

The consequence for roadmap planning is straightforward:

| License posture | Use it for | Avoid using it as |
|---|---|---|
| MIT / Apache 2.0 / BSD | Core SaaS frameworks, parsers, vector stores, orchestration, observability | Not a problem; ideal default |
| GPL / dual-license / special commercial terms | Selective internal services, prototypes, controlled environments | The default dependency for customer-managed or redistributed editions |
| Commercial APIs / managed services | OCR, rerank, managed DBs, managed memory where speed matters most | The only path to portability or compliance |

### Primary risks and mitigations

| Risk | Why it matters | Mitigation |
|---|---|---|
| Parsing fidelity is worse than expected | Everything downstream degrades if tables, headings, and reading order are wrong | Use parser confidence and page-level escalation; benchmark on your actual corpora before locking a vendor |
| Entity resolution merges the wrong things | Bad merges poison the entire graph | Require resolver confidence, alias audit trails, and reversible merge history |
| LLM extraction hallucinates relations | Synthetic edges create false “hidden connections” | Use schema-guided extraction, corroboration thresholds, and human review for high-impact facts |
| Cross-tenant leakage | Catastrophic trust failure for SaaS | Enforce tenant isolation in every store, use RLS and FGA, and test noisy-neighbor paths |
| Latency blows up on broad queries | Graph and rerank stages are expensive if unconstrained | Bounded candidate sets, bounded graph depth, precomputed summaries, and streaming responses |
| Re-embedding or schema migrations are painful | Production systems change models and ontologies constantly | Version everything independently; make reindex/re-embed a first-class workflow |
| Vendor lock-in accumulates silently | SaaS margins and sovereignty erode over time | Keep a strict internal interface around OCR, rerank, vector, and agent providers |

### Open questions and limitations

The highest-confidence recommendations above do **not** assume a specific cloud, a specific language mix, or a specific ontology; those three choices can materially change the optimal parser, embeddings, and graph schema. The report also relies heavily on official docs and project repos, but some performance claims in the OCR and managed-memory landscape are vendor-reported rather than neutral third-party benchmarks, so they should be treated as starting hypotheses for your own bakeoff, not as final truth. citeturn31view0turn31view4turn28view0turn27search5

The most robust final recommendation is therefore:

- build the **core control plane and provenance model yourself**,
- buy **OCR/parsing and reranking** where they save the most time,
- keep **vector, graph, and memory planes separable**,
- and make **evaluation, explainability, and tenant isolation** non-negotiable from the first production milestone. citeturn17view0turn28view0turn29view2turn33search2turn33search0turn33search3