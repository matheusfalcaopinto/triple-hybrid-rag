# Triple-Hybrid-RAG: Feature-by-Feature Gap Analysis

**Date:** 2026-06-08
**References:**
- `deep-research-report.md` — 217-line research synthesis on multimodal RAG / Agentic RAG SOTA (2022-2026)
- `rag_embedding_rerank_pipeline_guidelines.md` — 1634-line engineering guideline for local embedding/reranking pipelines

**Methodology:** Every model, technique, pipeline stage, and architectural pattern mentioned in either reference document is mapped against the codebase at `src/triple_hybrid_rag/`. Status categories: ✅ FULL (implemented and configurable), ⚠️ PARTIAL (exists but incomplete/not configurable), ❌ ABSENT (no code), 🔬 SCAFFOLD (capability registered but not implemented).

---

## PART 1: Ingestão e Preparação Multimodal (Deep Research §Ingestão)

### 1.1 PDF/DOCX/HTML/Imagem Loaders
**What:** Parsers that extract text, layout, tables, and metadata from common document formats.
**Why pertinent:** Foundation of any RAG pipeline. Without robust parsing, all downstream retrieval is compromised. The research report emphasizes that "a decisão de maior impacto costuma vir antes do embedding: como interpretar o documento bruto."
**Status:** ✅ FULL
**Implementation:** `src/triple_hybrid_rag/ingestion/loaders.py` → `DocumentLoader`. Supports PDF, DOCX, PPTX, TXT/MD, CSV, XLSX, IMAGE (PNG/JPG/WEBP/TIFF/BMP). File type auto-detection. `src/triple_hybrid_rag/ingestion/layout.py` adds layout-aware parsing with `LayoutUnitType` (TEXT, HEADING, TABLE, FIGURE, FORMULA, IMAGE, PAGE_REGION, OCR_SPAN).
**Gap:** No DOC (legacy Word) support. No EPUB.

### 1.2 Azure Document Intelligence
**What:** Managed cloud OCR service with text, layout, tables, and handwriting extraction.
**Why pertinent:** Research report calls it "Excelente para PoC e corpora empresariais heterogêneos."
**Status:** ❌ ABSENT
**Gap severity:** LOW — covered by existing OCR backends (Qwen3-VL, DeepSeek OCR).

### 1.3 Google Document AI
**What:** Google Cloud document parsing with layout and quality assessment.
**Why pertinent:** "Bom quando busca, storage e ML já vivem em GCP."
**Status:** ❌ ABSENT
**Gap severity:** LOW — covered by existing OCR backends.

### 1.4 AWS Textract
**What:** AWS document parsing with form/table extraction.
**Why pertinent:** "Natural em stacks AWS com S3/Lambda/EventBridge."
**Status:** ❌ ABSENT
**Gap severity:** LOW — covered by existing OCR backends.

### 1.5 Layout-Aware Encoder (LayoutLMv3 class)
**What:** Models that encode text + spatial layout jointly for Key Information Extraction (KIE).
**Why pertinent:** "preserva sinais espaciais e relacionais entre texto e layout. Ideal para KIE, contratos, faturas, compliance."
**Status:** ❌ ABSENT
**Implementation:** `src/triple_hybrid_rag/ingestion/layout.py` preserves layout metadata (bbox, page, block type) but uses post-hoc analysis, not a jointly-trained layout encoder.
**Gap severity:** MEDIUM — layout metadata is preserved but not leveraged by an encoder that models text+spatial relationships jointly. Important for legal/financial documents with forms and tables.

### 1.6 Donut (OCR-free Document Understanding)
**What:** End-to-end document parsing without explicit OCR, suitable for complex layouts.
**Why pertinent:** "evita OCR tradicional e modela parsing fim a fim. Útil quando OCR clássico destrói a estrutura do documento."
**Status:** ❌ ABSENT
**Gap severity:** LOW-MEDIUM — Qwen3-VL provides similar OCR-free understanding via vision-language model. No code references to Donut.

### 1.7 Nougat (Academic Paper Parsing)
**What:** Specialized parser for scientific papers with formula support.
**Why pertinent:** "especializado em documentos acadêmicos e fórmulas. Valioso para bases científicas e patentes."
**Status:** ❌ ABSENT
**Gap severity:** LOW — niche use case (scientific papers). Missing formula-aware parsing.

### 1.8 ColPali / Visual-First Document Retrieval
**What:** Treats rendered document pages as retrieval objects, producing multi-vector embeddings from page images. Bypasses OCR entirely for visual document understanding.
**Why pertinent:** Research report: "simplifica vários casos difíceis — tabelas, gráficos, fórmulas, anotações, disposição espacial — e reduz a dependência de OCR perfeito." Guidelines: "Use multimodal reranking only on top visual candidates."
**Status:** ⚠️ PARTIAL
**Implementation:** `src/triple_hybrid_rag/retrieval/multimodal.py` → `ColBERTRetriever` class exists for late-interaction retrieval, and `MultimodalRetriever` handles image+text modalities. `ChildChunk.image_embedding` stores image embeddings. However: no ColPali-specific page-level multi-vector indexing, no `ColPaliProcessor` for document page rendering, no Weaviate/Milvus multi-vector storage integration for ColPali vectors.
**Gap severity:** HIGH — this is one of the most impactful gaps. ColPali is the research report's #1 recommendation for visually rich PDFs. The codebase has the infrastructure (image embeddings, late-interaction retriever) but doesn't implement the full ColPali pipeline: page rendering → patch-level multi-vector embeddings → max-similarity scoring.

### 1.9 Saneamento Visual (Pre-OCR Image Processing)
**What:** Noise removal, rotation correction, binarization/adaptive threshold, margin cropping, resolution normalization.
**Why pertinent:** "três operações continuam decisivas" — image quality directly determines OCR quality. Essential for scanned documents.
**Status:** ⚠️ PARTIAL
**Implementation:** `src/triple_hybrid_rag/ingestion/ocr.py` → `GundamTilingConfig` handles large-image tiling (tile_size=1024, overlap=128, max_tiles=16). `OCRProcessor` has pre-processing hooks. But no explicit binarization, deskew, denoising, or resolution normalization pipeline.
**Gap severity:** LOW-MEDIUM — Gundam Tiling is present but the full pre-OCR visual pipeline (binarization, deskew) is not exposed as configurable stages.

### 1.10 Normalização Linguística (Language Detection + Translation)
**What:** Detect document language; optionally translate/expand queries. Use fastText for language ID, NLLB/FLORES for translation.
**Why pertinent:** "em cenários multilíngues, fastText e a família NLLB/FLORES continuam úteis como infraestrutura de language ID e tradução, mas não substituem embeddings multilíngues fortes."
**Status:** ❌ ABSENT
**Implementation:** No language detection anywhere in the codebase. No translation pipeline. No `fastText`, `langdetect`, or `lingua` integration. Config has no `rag_language` or `rag_default_language` fields.
**Gap severity:** HIGH for multilingual use cases. The codebase treats all documents as language-agnostic. This means: (a) no language-aware chunking, (b) no multilingual query expansion, (c) no cross-lingual retrieval optimization. The research report explicitly says "o melhor desenho raramente é 'traduzir tudo para inglês' antes de indexar" — but the codebase doesn't even detect language, let alone optimize for it.

### 1.11 Estrutura de Metadados (page_id, bbox, ordem de leitura)
**What:** Preserve spatial/document metadata through the pipeline: page number, bounding box, reading order, block type, table/figure markers, chunk relationships.
**Why pertinent:** "Quando isso é perdido cedo, o restante do pipeline compensa mal."
**Status:** ✅ FULL
**Implementation:** `src/triple_hybrid_rag/types.py` → `PageContent` has `page_number`, `image_data`, `has_images`, `is_scanned`, `ocr_confidence`. `ChildChunk` has `modality`, `embedding`, `image_embedding`, `image_data`, `alt_text`, `table_context`. `SearchResult` has `image_data`, `alt_text`, `table_context`. Layout ingestion preserves `LayoutUnitType` and spatial relationships. Provenance tracking in `src/triple_hybrid_rag/provenance.py`.

---

## PART 2: Chunking (Deep Research §Chunking + Guidelines §5)

### 2.1 Overlap Fixo (Fixed-Window Overlap)
**What:** Basic chunking with fixed token overlap between adjacent chunks.
**Why pertinent:** "ainda é útil como baseline."
**Status:** ✅ FULL
**Implementation:** `src/triple_hybrid_rag/core/chunker.py` → `HierarchicalChunker` with `rag_chunk_overlap_tokens` (default 50). Recursive character splitter with configurable overlap.

### 2.2 Semantic Chunking
**What:** Split at semantic boundaries (sentences, paragraphs, sections) rather than arbitrary token counts.
**Why pertinent:** "reduz cortes no meio de ideias."
**Status:** ✅ FULL
**Implementation:** `src/triple_hybrid_rag/core/semantic_boundary_planner.py` → `SemanticBoundaryPlanner`. Detects: sentence boundaries, heading levels, list items, code blocks, table markers, quote blocks. Produces `PlannedChunk` with boundary type metadata. Works alongside `HierarchicalChunker`.

### 2.3 Sentence-Window Retrieval
**What:** Index individual sentences but retrieve surrounding context window at query time.
**Why pertinent:** "melhora precisão local sem perder vizinhança."
**Status:** ✅ FULL
**Implementation:** `src/triple_hybrid_rag/retrieval/hierarchical.py` → `SentenceWindowRetriever`. Retrieves by sentence, expands to window.

### 2.4 Chunking Recursivo
**What:** Try splitting at the strongest separators first, fall back to weaker ones.
**Why pertinent:** "funciona bem como default genérico."
**Status:** ✅ FULL
**Implementation:** `HierarchicalChunker` uses ordered separators: `\n\n\n` → `\n\n` → `\n` → `. ` → `? ` → `! ` → `; ` → `, ` → ` ` → `""`. Iterative work queue instead of actual recursion for stack safety.

### 2.5 Chunking Hierárquico (Parent-Child)
**What:** Two-level chunks: small child chunks for precise retrieval, larger parent chunks for LLM context.
**Why pertinent:** Research report: "RAPTOR são melhores quando a consulta pede síntese de documento inteiro ou raciocínio multi-hop." Guidelines: "Parent-child chunks always."
**Status:** ✅ FULL
**Implementation:** `HierarchicalChunker` — parent (800-1000 tokens) + child (~200 tokens). At retrieval: `RAG.retrieve()` → `_expand_to_parents()` expands matched child chunks to parent context. `ParentDocumentRetriever` and `AutoMergingRetriever` in `retrieval/hierarchical.py`.

### 2.6 RAPTOR (Tree-of-Summaries)
**What:** Organize documents into a hierarchical tree of summaries at different levels of abstraction.
**Why pertinent:** "melhores quando a consulta pede síntese de documento inteiro ou raciocínio multi-hop."
**Status:** ❌ ABSENT
**Implementation:** No tree-of-summaries, no hierarchical clustering of chunks into topic trees, no multi-level summary generation during ingestion. The parent-child chunker is strictly two-level and doesn't summarize.
**Gap severity:** MEDIUM — important for synthesis queries (e.g., "summarize the entire document about X"). The parent-child approach handles local context but not global synthesis.

### 2.7 Chunking Adaptativo com Layout
**What:** Use layout information, semantic boundaries, and information density to determine chunk boundaries.
**Why pertinent:** "deve usar informação de layout, delimitação semântica e densidade informacional, não apenas contagem de tokens."
**Status:** ⚠️ PARTIAL
**Implementation:** `SemanticBoundaryPlanner` detects structure boundaries and `HierarchicalChunker` has parent/child levels. But no information density scoring, no adaptive sizing based on content complexity, and layout information from `layout.py` is not fed into the chunker.
**Gap severity:** LOW-MEDIUM — the combination of `SemanticBoundaryPlanner` + `HierarchicalChunker` covers most needs. Only missing: density-based adaptation and layout-chunker integration.

### 2.8 Code-Aware Chunking (AST/Symbol)
**What:** Chunk code by function, class, method, interface — using AST/syntax-tree boundaries, not text splitting.
**Why pertinent:** Guidelines: "Use AST/symbol-aware chunking for code. Do not rely on generic semantic chunking as the primary method."
**Status:** ✅ FULL
**Implementation:** `src/triple_hybrid_rag/code_ast_chunker.py` for AST-based chunking. `src/triple_hybrid_rag/ingestion/code_aware.py` for code-aware ingestion pipeline. `src/triple_hybrid_rag/code_source_scanner.py` for source scanning. Stores `repo`, `path`, `language`, `symbol`, `symbol_type`, `parent_symbol`, `imports`, `exports`, `calls`, `called_by`, `commit` metadata. `src/triple_hybrid_rag/code_blast_radius.py` for dependency analysis.

### 2.9 Modality-Specific Chunk Sizes
**What:** Different chunk sizes per modality: code (function/method), OCR (layout blocks), tables (table+summary), video (10-60s clips), audio (VAD segment).
**Why pertinent:** Guidelines: explicit table mapping chunk sizes to 8 different data types.
**Status:** ❌ ABSENT
**Implementation:** Single global chunk config (`rag_parent_chunk_tokens=800`, `rag_child_chunk_tokens=200`) applies to all modalities. No per-modality chunk size configuration.
**Gap severity:** MEDIUM — all modalities share chunk sizes, which is suboptimal for code (should be function-scoped) and tables (should preserve whole tables).

### 2.10 Contextual Embedding Headers
**What:** Prepend document title, heading path, and chunk type to the text before embedding, so the embedding captures context beyond the raw chunk text.
**Why pertinent:** Guidelines: "A good embedding unit contains: document/source title, heading path, chunk type, modality, page metadata, concise contextual header." Research report: "Contextual Retrieval combina contextual embeddings, contextual BM25 e reranking, reportando grande redução de falhas de recuperação."
**Status:** ⚠️ PARTIAL
**Implementation:** `HierarchicalChunker` extracts `section_heading` and stores it on `ParentChunk`. But there is no dedicated `embedding_text` field that enriches chunks with document title, heading path, and contextual summary before embedding. The embedder receives raw `chunk.text`, not context-enriched text. The guidelines explicitly recommend: "Always distinguish text (clean content for final answer) vs embedding_text (context-enriched for search)."
**Gap severity:** HIGH — this is the Anthropic Contextual Retrieval pattern, which the research report cites as producing "grande redução de falhas de recuperação." The codebase has the infrastructure (parent-child, section headings) but doesn't synthesize contextual embedding text.

---

## PART 3: Embedding Models (Deep Research §Recuperação + Guidelines §3-4)

### 3.1 Qwen3-Embedding Family (0.6B/4B/8B)
**What:** Text embedding models from Alibaba's Qwen3 family. Guidelines recommend 0.6B for speed, 4B/8B for quality.
**Why pertinent:** Guidelines: "Qwen3-Embedding-4B or 8B for quality. Qwen3-Embedding-0.6B for speed." The guidelines' full recommended stack is built around this family.
**Status:** ⚠️ PARTIAL
**Implementation:** Only `qwen3-vl-embedding-2b` is used (configured in `rag_embed_model`). This is a multimodal model, not the pure-text Qwen3-Embedding series. The guidelines explicitly recommend separate text embedding models for text/code/OCR/transcripts and VL models for images/visual docs. No 0.6B, 4B, or 8B text embedding variants are configurable.
**Gap severity:** HIGH — the guidelines' entire budget strategy (0.6B for hot path, 4B/8B for quality) is impossible without these models. The current codebase uses a single 2B multimodal model for everything, which is neither the fastest nor the highest quality option.

### 3.2 BGE-M3 (dense + sparse + multi-vector)
**What:** BAAI's BGE-M3 unifies dense, sparse, and multi-vector embeddings in a single backbone supporting 100+ languages with 8K-token window.
**Why pertinent:** Research report: "BGE-M3 unifica dense, sparse e multi-vector no mesmo modelo, com suporte a mais de 100 idiomas e janelas longas." Guidelines: "BGE-M3 for robust multilingual baseline." Both documents cite it as a key model.
**Status:** ❌ ABSENT
**Implementation:** No reference to BGE-M3 anywhere in source code. The `SpladeEncoder` provides sparse retrieval but via separate TF-IDF approximation, not via BGE-M3's unified sparse vectors. `rag_embed_model` is hardcoded to `qwen3-vl-embedding-2b`.
**Gap severity:** CRITICAL — this is the single most recommended embedding model across both reference documents. It provides multilingual support, long-context windows, AND unified sparse+dense vectors from one model. The codebase has no path to use it.

### 3.3 Multilingual E5
**What:** Microsoft's multilingual E5 — strong open-source baseline for multilingual retrieval.
**Why pertinent:** Research report: "multilingual E5 permanece uma referência open-source muito forte em retrieval multilíngue."
**Status:** ❌ ABSENT
**Implementation:** Not referenced.
**Gap severity:** MEDIUM — BGE-M3 covers similar ground. But E5 is lighter and widely benchmarked.

### 3.4 OpenAI text-embedding-3-small/large
**What:** OpenAI's embedding API with `dimensions` parameter for Matryoshka truncation, L2-normalized outputs.
**Why pertinent:** Research report: "bom desempenho geral, suporte multilíngue melhorado e um parâmetro de encurtamento dimensional."
**Status:** ❌ ABSENT
**Implementation:** OpenAI integration exists for LLM (`openai_model: gpt-5`) but not for embeddings. `rag_embed_provider` accepts `jina` or `local`, not `openai`.
**Gap severity:** LOW — Jina embeddings cover similar ground (cloud API, Matryoshka). OpenAI embeddings would be a nice-to-have provider option.

### 3.5 Jina Embeddings v3/v4
**What:** Jina AI's multimodal embedding API. v3 focused on long-context with LoRA task adapters. v4 is the latest with 2048d→1024d Matryoshka.
**Why pertinent:** Research report: "empurra o eixo de long context e task-specific adapters via LoRA." Guidelines: task-aware `retrieval.query` vs `retrieval.passage`.
**Status:** ✅ FULL
**Implementation:** `src/triple_hybrid_rag/core/jina_embedder.py` → `JinaEmbedder`. jina-embeddings-v4, 2048d→1024d Matryoshka, task-specific parameters (`retrieval.query` for queries, `retrieval.passage` for documents), rate-limited (500 RPM), configurable batch size. Default provider (`rag_embed_provider=jina`).

### 3.6 SigLIP / SigLIP 2
**What:** Google's SigLIP — strong image-text contrastive encoder. SigLIP 2 adds multilingual support.
**Why pertinent:** Research report: "para imagem-texto geral, SigLIP e SigLIP 2 são referências fortes."
**Status:** ❌ ABSENT
**Implementation:** Not referenced.
**Gap severity:** MEDIUM — image-text alignment is handled by Qwen3-VL-Embedding and Jina embeddings. SigLIP would be an alternative, not a critical gap.

### 3.7 ImageBind (6 modalities)
**What:** Meta's ImageBind unifies image, text, audio, depth, thermal, and IMU in a single embedding space.
**Why pertinent:** Research report: "é importante por unificar seis modalidades em um espaço comum."
**Status:** ❌ ABSENT
**Implementation:** Not referenced.
**Gap severity:** LOW — the 6-modality unification is powerful for research but heavy for production. The codebase's immediate need is text+image+table, which is covered.

### 3.8 CLAP (Audio-Text)
**What:** Audio-text retrieval and classification model.
**Why pertinent:** Research report: "faz o mesmo para áudio-texto."
**Status:** ❌ ABSENT
**Implementation:** Not referenced. Audio modality exists as `ModalityType.AUDIO` but no audio processing pipeline, so CLAP is premature.
**Gap severity:** LOW — prerequisite is audio ingestion pipeline (see §9.1).

### 3.9 NVIDIA Nemotron Embed-VL
**What:** NVIDIA's multimodal visual-language embedding model with 1B parameters.
**Why pertinent:** Guidelines: recommended for image/visual document embeddings.
**Status:** ✅ FULL
**Implementation:** `src/triple_hybrid_rag/core/local_vrag_embedder.py` → `LocalVisualRAGEmbedder`. Uses Nemotron-Embed-VL-1B via local VRAG API, 2048-dim embeddings, multipart form-data interface.
**Gap severity:** NONE — implemented.

---

## PART 4: Indexação e Bancos Vetoriais (Deep Research §Recuperação)

### 4.1 PostgreSQL + pgvector
**What:** Vector similarity extension for PostgreSQL. HNSW indexing, cosine/L2/IP distance.
**Why pertinent:** The project's primary storage. Port 54332.
**Status:** ✅ FULL
**Implementation:** `asyncpg` pool, `rag_semantic_search()` Postgres function, pgvector HNSW indexes. `src/triple_hybrid_rag/rag.py` → `_semantic_search()`.

### 4.2 FAISS
**What:** Meta's library for efficient vector similarity search, clustering, compression (IVF, PQ, HNSW), and GPU support.
**Why pertinent:** Research report: "segue como bloco fundamental: busca, clustering, compressão e transformação vetorial, com suporte forte a GPU." "excelente para benchmark, pesquisa e embeddings densos em larga escala."
**Status:** ❌ ABSENT
**Implementation:** Not integrated. PostgreSQL+pgvector handles all vector search.
**Gap severity:** LOW — PostgreSQL+pgvector is the project's chosen vector store. FAISS would be useful for local-only or benchmark scenarios but is not required for the current architecture.

### 4.3 Milvus
**What:** Open-source vector database with multi-vector hybrid search, compression (HNSW_PQ/SQ, IVF_PQ), distributed operation.
**Why pertinent:** "muitos índices, multi-vector hybrid search, compressão." "produção open-source e alta escala."
**Status:** ❌ ABSENT
**Implementation:** Not integrated.
**Gap severity:** LOW — the project is PostgreSQL-centric. Milvus would be an alternative backend, not a gap.

### 4.4 Weaviate
**What:** Vector DB with hybrid search (BM25+vector), named vectors, multi-vector support, ColBERT/ColPali integration.
**Why pertinent:** "RAG com múltiplas representações por objeto." "ColBERT/ColPali."
**Status:** ❌ ABSENT
**Implementation:** Not integrated.
**Gap severity:** LOW-MEDIUM — Weaviate's ColBERT/ColPali support is relevant if ColPali is adopted (see §1.8). Without ColPali, PostgreSQL+pgvector suffices.

### 4.5 OpenSearch
**What:** Search engine with native BM25, full-text, neural sparse, hybrid query, RRF, and vector search.
**Why pertinent:** "RAG empresarial com busca híbrida forte." "full-text, filtros, neural sparse, hybrid query, RRF."
**Status:** ❌ ABSENT
**Implementation:** Not integrated. RRF is implemented custom in `core/fusion.py` and `retrieval/adaptive_fusion.py`.
**Gap severity:** LOW — the RRF logic is implemented in code, not dependent on OpenSearch.

### 4.6 Pinecone
**What:** Managed vector DB with serverless scaling, dense+sparse+full-text+rerank integration.
**Why pertinent:** "equipes que priorizam time-to-production."
**Status:** ❌ ABSENT
**Implementation:** Not integrated.
**Gap severity:** LOW — PostgreSQL+pgvector is the chosen backend.

### 4.7 Multi-Index Architecture (7 specialized indexes)
**What:** Guidelines: separate indexes for text, code, image, table, keyword (BM25), symbol (code), and graph (entities/relations).
**Why pertinent:** "Use multiple indexes." Each index optimized for its modality.
**Status:** ⚠️ PARTIAL
**Implementation:** 4 retrieval channels: lexical (BM25), semantic (vector), graph (Cypher/SQL), SPLADE (sparse). But no separate image-only index, code-symbol index, or table-column index. `MultimodalRetriever` wraps modalities but doesn't maintain separate vector stores per modality.
**Gap severity:** MEDIUM — for production scale, separate indexes with different embedding models per modality would improve precision. Currently all embeddings go through the same pgvector index.

---

## PART 5: Recuperação Multiestágio (Deep Research §Recuperação + Guidelines §9)

### 5.1 Dense + Sparse + Visual Retrieval (1st Stage)
**What:** Retrieve from dense (vector), sparse (BM25/SPLADE), and optionally visual (ColPali) channels, fusing with RRF k=60.
**Why pertinent:** Guidelines: "retrieve many candidates cheaply → normalize → fusion → rerank." Research report: "dense + sparse no primeiro estágio, reranker no segundo, MMR/diversificação no terceiro."
**Status:** ✅ FULL
**Implementation:** `src/triple_hybrid_rag/retrieval/service.py` → `RetrievalService.retrieve()`: lexical (FTS) + semantic (pgvector HNSW) + graph (Cypher) + optional SPLADE. `src/triple_hybrid_rag/core/fusion.py` → `RRFFusion.fuse()` with k=60, weighted per channel.

### 5.2 Weighted RRF with k=60
**What:** Reciprocal Rank Fusion with configurable channel weights and k=60 constant.
**Why pertinent:** "Default k=60." Both reference documents standardize on this value.
**Status:** ✅ FULL
**Implementation:** `core/fusion.py` → `RRF_K = 60`. Weights: `rag_lexical_weight=0.7`, `rag_semantic_weight=0.8`, `rag_graph_weight=1.0`. Formula: `score = weight * 1/(k + rank)`.

### 5.3 Adaptive RRF (Query-Aware Weights)
**What:** Dynamically adjust fusion weights based on query characteristics (intent, complexity, entity density, temporal signals).
**Why pertinent:** "Adaptive Fusion — Query-aware weight tuning" (README).
**Status:** ✅ FULL
**Implementation:** `src/triple_hybrid_rag/retrieval/adaptive_fusion.py` → `AdaptiveRRFFusion`. ML-predicted weights based on `QueryFeatureExtractor` (20+ features), 8 query intents, score-variance smoothing.

### 5.4 Reranking Cascade (4 stages)
**What:** Guidelines: recall → cheap fusion → modality-specific rerank → context expansion → optional verifier.
**Why pertinent:** "Reranking should be modality-aware."
**Status:** ⚠️ PARTIAL
**Implementation:** `src/triple_hybrid_rag/retrieval/multi_stage_rerank.py` → `MultiStageReranker`: Stage 1 (bi-encoder filter) → Stage 2 (LLM cross-encoder) → Stage 3 (MMR diversity) → Stage 4 (score calibration). Missing: explicit modality dispatch (text reranker vs visual reranker). Both use the same `Reranker` regardless of modality. Guidelines recommend: "text/code/OCR/transcript → text reranker, image/visual-doc → multimodal reranker."
**Gap severity:** MEDIUM — the reranker is uniform, not modality-aware.

### 5.5 Bi-Encoder Filtering (Stage 1)
**What:** Fast approximate filtering of top 100 candidates before expensive cross-encoder scoring.
**Why pertinent:** First stage of the reranking cascade. Reduces cross-encoder cost.
**Status:** ✅ FULL
**Implementation:** `MultiStageReranker` Stage 1: bi-encoder filtering (100→30). `rag_rerank_stage1_enabled`, `rag_rerank_stage1_top_k=100`.

### 5.6 Cross-Encoder LLM Scoring (Stage 2)
**What:** LLM scores each (query, document) pair individually or as a batch.
**Why pertinent:** Second stage of reranking. Higher accuracy than bi-encoder.
**Status:** ✅ FULL
**Implementation:** `MultiStageReranker` Stage 2: cross-encoder LLM scoring (30→10). `rag_rerank_stage2_model=gpt-4o-mini`, `rag_rerank_stage2_batch_size=10`.

### 5.7 Listwise Reranker (RankGPT-style)
**What:** LLM ranks all candidates at once (listwise) rather than scoring individually (pointwise).
**Why pertinent:** Can capture relative relevance better than pointwise scoring.
**Status:** ✅ FULL
**Implementation:** `src/triple_hybrid_rag/retrieval/multi_stage_rerank.py` → `ListwiseReranker`. RankGPT-style prompting.

### 5.8 MMR Diversity (Stage 3)
**What:** Maximal Marginal Relevance — balance relevance and diversity in final results.
**Why pertinent:** Prevents returning 10 near-identical chunks from the same section.
**Status:** ✅ FULL
**Implementation:** `MultiStageReranker` Stage 3: MMR diversity with `rag_rerank_mmr_lambda=0.7`.

### 5.9 Score Calibration (Stage 4)
**What:** Normalize and calibrate reranker scores to produce comparable confidence values.
**Why pertinent:** Enables downstream confidence-based filtering and abstention.
**Status:** ✅ FULL
**Implementation:** `MultiStageReranker` Stage 4: score calibration (min-max normalization). `rag_rerank_stage4_enabled=True`.

### 5.10 Reranking Budgets per Modality
**What:** Guidelines: text reranker (top 50-200), code reranker (top 30-100), image/VL reranker (top 10-50), video (text rerank 50-200, visual rerank 10-20).
**Why pertinent:** "Cross-encoder reranking is expensive. Use budgets."
**Status:** ❌ ABSENT
**Implementation:** `rag_rerank_top_k=20` is a single global value. No per-modality budget limits. No constraint on how many candidates are sent to visual vs text reranker.
**Gap severity:** MEDIUM — cost control for expensive multimodal reranking is not implemented.

---

## PART 6: Reranker Models (Deep Research §Rerankers + Guidelines §9)

### 6.1 Cross-Encoder (SentenceTransformers)
**What:** Classic cross-encoder baseline using SBERT library.
**Why pertinent:** Research report: "baseline sólido e open-source."
**Status:** ❌ ABSENT
**Implementation:** Not integrated. The codebase uses API-based LLM rerankers (Qwen3-VL-Reranker via /rerank, Jina Reranker, GPT-4o-mini). No SBERT cross-encoder integration.
**Gap severity:** LOW — covered by LLM-based reranking, but SBERT would provide a local, dependency-free baseline.

### 6.2 Qwen3-Reranker Family (0.6B/4B/8B)
**What:** Qwen3's reranker model family in three sizes.
**Why pertinent:** Guidelines: "Qwen3-Reranker-0.6B for hot path. Qwen3-Reranker-4B/8B for quality." The guidelines' entire reranking budget strategy depends on this family.
**Status:** ⚠️ PARTIAL
**Implementation:** Only `qwen3-vl-reranker-2b` is used (configured in `rag_rerank_model`). This is a multimodal model, not the pure-text Qwen3-Reranker series. No 0.6B variant for hot path, no 4B/8B for quality escalation. The guidelines explicitly recommend the 0.6B variant for high-throughput reranking.
**Gap severity:** HIGH — the 0.6B variant is critical for cost-effective hot-path reranking. Without it, every reranking call goes through the heavier 2B model or the paid Jina API.

### 6.3 BGE-Reranker-v2-m3
**What:** BAAI's multilingual cross-encoder reranker, pairs well with BGE-M3 embeddings.
**Why pertinent:** Research report: "forte em cenários multilíngues e fácil de integrar com BGE stack."
**Status:** ❌ ABSENT
**Implementation:** Not referenced.
**Gap severity:** MEDIUM — pairs with missing BGE-M3 embeddings. Would be important if BGE-M3 is adopted.

### 6.4 Jina Reranker v2/v3
**What:** Jina AI's reranker API. v2 supports multilingual cross-language reranking. v3 is listwise.
**Why pertinent:** Research report: "foco em precisão cross-language." Guidelines: recommended for cloud reranking.
**Status:** ✅ FULL
**Implementation:** `src/triple_hybrid_rag/core/jina_reranker.py` → `JinaReranker` with `jina-reranker-v3`. Listwise scoring. Configurable top_n and timeout. Default reranker provider (`rag_rerank_provider=jina`).

### 6.5 Cohere Rerank
**What:** Cohere's cloud reranker API with strong precision and long document handling.
**Why pertinent:** "ótima precisão com integração simples; lida bem com docs longos."
**Status:** ❌ ABSENT
**Implementation:** Not integrated.
**Gap severity:** LOW — Jina Reranker covers similar needs.

### 6.6 Pinecone Rerank
**What:** Pinecone's integrated reranker optimized for their vector DB.
**Why pertinent:** "integrado ao fluxo Pinecone e otimizado para RAG."
**Status:** ❌ ABSENT (Pinecone not used)
**Gap severity:** NONE — not applicable without Pinecone.

### 6.7 ColBERTv2 / PLAID (Late Interaction)
**What:** Late interaction (token-level matching after retrieval) for high-quality search.
**Why pertinent:** "qualidade muito alta mantendo escalabilidade melhor que cross-encoder puro."
**Status:** ⚠️ PARTIAL
**Implementation:** `src/triple_hybrid_rag/retrieval/multimodal.py` → `ColBERTRetriever` exists with late-interaction logic. But: no ColBERT model loading, no token-level embeddings, no PLAID-style indexing. The retriever class is a structural placeholder.
**Gap severity:** MEDIUM — the infrastructure exists but without an actual ColBERT model, the late-interaction retriever doesn't function.

### 6.8 NVIDIA Nemotron Rerank-VL
**What:** NVIDIA's multimodal reranker for visual content.
**Why pertinent:** Guidelines: "multimodal reranker. Nemotron Rerank-VL for lighter NVIDIA path."
**Status:** ✅ FULL
**Implementation:** `src/triple_hybrid_rag/core/local_vrag_reranker.py` → `LocalVisualRAGReranker`. Nemotron-Rerank-VL-1B via local VRAG API.

---

## PART 7: Técnicas Avançadas de Retrieval (Deep Research §Geração Aterrada)

### 7.1 HyDE (Hypothetical Document Embeddings)
**What:** Generate a hypothetical answer document from the query, then embed and search with that document.
**Why pertinent:** Research report: "Self-RAG introduz a ideia de o próprio modelo decidir quando recuperar." HyDE bridges the semantic gap between short queries and long documents.
**Status:** ✅ FULL
**Implementation:** `src/triple_hybrid_rag/retrieval/hyde.py` → `HyDEGenerator` + `HyDEEnsemble`. 7 intent-specific prompt templates (factual, procedural, comparative, entity_lookup, relational, technical, default). Multi-temperature ensemble mode [0.3, 0.7, 1.0]. Query embedding fallback on generation failure. `rag_hyde_enabled=True`, `rag_hyde_model=gpt-4o-mini`.

### 7.2 Self-RAG
**What:** Self-reflective RAG: model decides if retrieval is needed → retrieves → evaluates relevance → evaluates factual support → critiques → revises.
**Why pertinent:** "Self-RAG introduz a ideia de o próprio modelo decidir quando recuperar e quando refletir sobre o que recuperou." Core technique in the references.
**Status:** ✅ FULL
**Implementation:** `src/triple_hybrid_rag/retrieval/self_rag.py` → `SelfRAG`. Retrieve/no-retrieve decisions (YES/NO/CONTINUE), relevance evaluation (LLM-scored 0-10), support evaluation (FULLY/PARTIALLY/NO), critique & revise loop. `AdaptiveRAG` variant learns optimal strategies per query category. `rag_self_rag_enabled=True` (feature flag; default strategy is `rag_strategy=self_rag`).

### 7.3 Corrective RAG (CRAG)
**What:** Evaluate retrieval quality and take corrective actions: CORRECT → use retrieved, INCORRECT → refine query or web search, AMBIGUOUS → hybrid.
**Why pertinent:** Research report: "adiciona um avaliador leve da qualidade dos documentos recuperados e aciona buscas suplementares quando a recuperação falha."
**Status:** ✅ FULL
**Implementation:** `src/triple_hybrid_rag/retrieval/corrective_rag.py` → `CorrectiveRAG`. Quality assessment (CORRECT/INCORRECT/AMBIGUOUS), corrective actions: `use_retrieved`, `web_search`, `refine_query`, `knowledge_only`, `hybrid`. `KnowledgeRefiner` strips irrelevant info and decomposes into atomic facts. `rag_corrective_rag_enabled=True` (feature flag).

### 7.4 Agentic RAG
**What:** Tool-using LLM agent with ReAct reasoning loop that can search, calculate, summarize, and orchestrate multi-step queries.
**Why pertinent:** Research report: "frameworks e padrões modernos enfatizam workflows stateful, limites de custo e iterações, seleção disciplinada de ferramentas, memória curta bem delimitada." Guidelines: "for tool-using agents with tool use, decomposition and short memory."
**Status:** ✅ FULL
**Implementation:** `src/triple_hybrid_rag/retrieval/agentic_rag.py` → `AgenticRAG`. ReAct loop (max 5 iterations, max 10 tool calls). 3 built-in tools: `SearchTool`, `CalculateTool`, `SummarizeTool`. Tool policy enforcement, timeout handling, JSON/XML/text action parsing. LangGraph checkpointing. Streaming events. `rag_agentic_rag_enabled=True` (feature flag).

### 7.5 Multimodal Retriever
**What:** Retrieve across text, image, table, code, audio, and video modalities with cross-modal fusion.
**Why pertinent:** Research report: "para vídeo e áudio, a prática que mais se sustenta em produção continua sendo indexação dual."
**Status:** ✅ FULL (text/image/table/code), ❌ ABSENT (audio/video)
**Implementation:** `src/triple_hybrid_rag/retrieval/multimodal.py` → `MultimodalRetriever` with `ModalityType`: TEXT, IMAGE, TABLE, CODE, AUDIO, VIDEO. Late interaction, cross-modal fusion, modality weights. But: AUDIO and VIDEO are declared only — no actual audio/video retrieval pipeline.

### 7.6 SPLADE Sparse Retrieval
**What:** Learned sparse representations (neural sparse) as an alternative/complement to BM25.
**Why pertinent:** Research report mentions SPLADE as part of the retrieval toolkit. README lists SPLADE as a feature.
**Status:** ✅ FULL
**Implementation:** `src/triple_hybrid_rag/retrieval/splade.py` → `SpladeEncoder` + `SpladeRetriever`. TF-IDF fallback when actual SPLADE model unavailable. Term expansion heuristics, inverted index, hybrid dense+sparse weighted search (sparse=0.3, dense=0.7).

### 7.7 Query Expansion (Multi-Query + PRF)
**What:** Generate multiple query variants and expand with pseudo-relevance feedback from top retrieved documents.
**Why pertinent:** Research report: "RAG-Fusion with query variants." Guidelines: "Generate 3–8 expansions. Use expansions in recall stage."
**Status:** ✅ FULL
**Implementation:** `src/triple_hybrid_rag/retrieval/query_expansion.py` → `QueryExpander` + `RAGFusion`. Multi-query generation (3 variants), PRF (`rag_query_prf_enabled=True`, top_k=3, num_terms=10), synonym expansion, query decomposition. `rag_query_expansion_num_variants=3`.

### 7.8 Query Router (Intent Classification)
**What:** Classify query intent and route to the optimal retrieval strategy.
**Why pertinent:** "Query Router — Route to appropriate RAG strategy." Ensures factual questions use different retrieval than procedural ones.
**Status:** ✅ FULL
**Implementation:** `src/triple_hybrid_rag/retrieval/query_router.py` → `QueryRouter` + `QueryClassifier`. 7 categories: FACTUAL, PROCEDURAL, CONCEPTUAL, COMPARATIVE, EXPLORATORY, LOOKUP, ANALYTICAL. 7 strategies: SEMANTIC_HEAVY, LEXICAL_HEAVY, GRAPH_HEAVY, HYBRID_BALANCED, DENSE_SPARSE_HYBRID, SEMANTIC_ONLY, LEXICAL_ONLY. `AdaptiveRouter` learns from feedback.

### 7.9 Query Planner
**What:** Decompose complex queries into sub-queries, identify retrieval channels needed, detect intent.
**Why pertinent:** "QueryPlanner.plan() + plan_advanced() for intent analysis."
**Status:** ✅ FULL
**Implementation:** `src/triple_hybrid_rag/core/query_planner.py` → `QueryPlanner`. GPT-5-based decomposition (lexical keywords, semantic rephrase, Cypher query). `plan_advanced()` detects intent: DISCOVERY, MEMORY, MULTIMODAL, WEB, GENERAL.

### 7.10 Contextual Retrieval (Anthropic)
**What:** At ingestion time, prepend document title + section summary to each chunk before embedding. This contextualizes chunks so retrieval is aware of the broader document context.
**Why pertinent:** Research report: "Contextual Retrieval combina contextual embeddings, contextual BM25 e reranking, reportando grande redução de falhas de recuperação." One of the most impactful recent techniques.
**Status:** ❌ ABSENT
**Implementation:** No chunk contextualization at embedding time. `HierarchicalChunker` extracts `section_heading` but doesn't synthesize a contextual header (document title + heading path + summary). The embedder receives raw `chunk.text`, not context-enriched text. No separate `embedding_text` vs `text` distinction.
**Gap severity:** CRITICAL — this is the Anthropic-recommended pattern that the research report cites as producing "grande redução de falhas de recuperação." Adding contextual headers to embedding text is a low-cost, high-impact change.

### 7.11 RAG-Fusion
**What:** Generate multiple query variants, retrieve for each, fuse results. Different from standard RRF which fuses channels for a single query.
**Why pertinent:** Listed as core technique in both references.
**Status:** ✅ FULL
**Implementation:** `src/triple_hybrid_rag/retrieval/query_expansion.py` → `RAGFusion`. Generates query variants, retrieves for each, fuses with RRF across variants.

### 7.12 Pluggable Strategy Pattern
**What:** Swappable RAG strategies (SelfRAG, AgenticRAG, CorrectiveRAG) selectable at runtime via configuration.
**Why pertinent:** "Pluggable Strategies — Swappable SelfRAG/Agentic/Corrective implementations."
**Status:** ✅ FULL
**Implementation:** `src/triple_hybrid_rag/retrieval/strategies.py` → `RAGStrategy` (Protocol), `SelfRAGStrategy`, `AgenticRAGStrategy`, `CorrectiveRAGStrategy`, `StrategyRegistry`, `RAGStrategyRouter`. Config-driven via `rag_strategy` (default: `self_rag`).

---

## PART 8: Context Packing & Generation (Deep Research §Geração Aterrada)

### 8.1 Context Packing with Token Budget
**What:** Pack retrieved chunks into a context window with explicit token budget, diversity constraints, and citation preservation.
**Why pertinent:** Research report: "o segundo maior erro em RAG é desperdiçar contexto. Contexto demais aumenta custo e ruído; contexto de menos prejudica grounding."
**Status:** ✅ FULL
**Implementation:** `src/triple_hybrid_rag/retrieval/context_packing.py` → `ContextPacker` with `ContextPackingBudget` (max_tokens=1200, max_candidates=8, near_clone_threshold=0.9). `PackedContextItem` preserves citation_label, evidence_id, document_id, chunk_id, page, spans, heading_path.

### 8.2 Near-Clone Detection
**What:** Detect and filter near-identical chunks before packing.
**Why pertinent:** Prevents wasting token budget on redundant content.
**Status:** ✅ FULL
**Implementation:** `ContextPacker` near-clone threshold (0.9 cosine similarity).

### 8.3 Context Compression (Extractive/Abstractive/Hybrid)
**What:** Compress retrieved context to fit within LLM token limits using extractive (top sentences), abstractive (LLM summarization), or hybrid approaches.
**Why pertinent:** "quando o orçamento aperta, sumarização hierárquica e retrieval por diferentes níveis de abstração tendem a superar uma pilha plana de chunks locais."
**Status:** ✅ FULL
**Implementation:** `src/triple_hybrid_rag/retrieval/context_compression.py` → `ContextCompressor`. 4 strategies: EXTRACTIVE (top sentences), ABSTRACTIVE (LLM summarization), HYBRID, TRUNCATE. Preserves quotes and code blocks. Configurable target compression ratio (50%).

### 8.4 Diversity Optimization (MMR + DPP)
**What:** Maximize diversity (MMR) or sample determinantal point processes (DPP) to ensure retrieved results cover different aspects.
**Why pertinent:** Research report: "diversidade temática."
**Status:** ✅ FULL
**Implementation:** `src/triple_hybrid_rag/retrieval/diversity.py` → `DiversityOptimizer`. MMR (λ=0.7), DPP (greedy MAP), source diversity (max_per_document=3, max_per_page=2), intent-based round-robin.

### 8.5 Política de Citação (Citation Policy)
**What:** Attach source citations to generated answers, including document, chunk, page, and span information.
**Why pertinent:** "grounding."
**Status:** ✅ FULL
**Implementation:** `src/triple_hybrid_rag/citations.py` → citation assembly with document_id, chunk_id, evidence_id, page, span, heading_path. `src/triple_hybrid_rag/provenance.py` → provenance chain tracking.

### 8.6 Detecção de "Unanswerable" (Answerability)
**What:** Before generating, check if the retrieved context is sufficient to answer the query. If not, abstain.
**Why pertinent:** Research report: "detecção de unanswerable e possibilidade de abstenção ou reconsulta." The research report's pseudocode includes `answerability_classifier()`.
**Status:** ⚠️ PARTIAL
**Implementation:** `src/triple_hybrid_rag/citations.py` → `abstained` property. `retrieval/service.py` has `verification_status: abstain` for refused queries. `capabilities.py` registers `research.abstain_clarify_policy` in SCAFFOLD_ONLY state. But: no runtime `answerability_classifier(query, context)` function. No pre-generation confidence threshold. Abstention is a research scaffold, not an active feature.
**Gap severity:** HIGH — the research report considers abstention a core component of the retrieval pipeline. Without it, the system may confidently generate hallucinations when context is insufficient.

### 8.7 Child-to-Parent Context Expansion
**What:** When a child chunk matches, expand to include its parent chunk for broader context.
**Why pertinent:** Guidelines: "Retrieve child → expand to parent before generation."
**Status:** ✅ FULL
**Implementation:** `RAG.retrieve()` → `_expand_to_parents()` expands child chunks to parent context. `ParentDocumentRetriever`, `SentenceWindowRetriever`, `AutoMergingRetriever` in `retrieval/hierarchical.py`.

### 8.8 Modality-Specific Context Expansion
**What:** Guidelines: text child → parent section, OCR block → page image, code symbol → imports+file, video clip → neighboring transcript, audio → neighboring speaker turns.
**Why pertinent:** Each modality needs different context expansion logic.
**Status:** ⚠️ PARTIAL
**Implementation:** Parent-child expansion covers text. But no code→imports expansion, no OCR block→page image expansion, no video/audio expansion. `AutoMergingRetriever` handles some of this generically.
**Gap severity:** MEDIUM — important for code and OCR contexts especially.

---

## PART 9: Multimodal Capabilities (Guidelines §7-8)

### 9.1 Audio Ingestion & Retrieval
**What:** VAD (Voice Activity Detection) → ASR → diarization → transcript chunks → text embeddings. Use raw audio embeddings only for sound events, music, machine noise.
**Why pertinent:** Guidelines: "For RAG over spoken content, ASR transcript embeddings are usually the correct default."
**Status:** ❌ ABSENT
**Implementation:** `ModalityType.AUDIO` declared in `retrieval/multimodal.py` but: no VAD, no ASR (Whisper/Wav2Vec2), no diarization, no transcript chunking, no audio file loaders. Zero audio processing code.
**Gap severity:** HIGH — audio is a primary modality for meeting transcripts, podcasts, customer calls. The codebase declares support but has zero implementation.

### 9.2 Video Ingestion & Retrieval
**What:** Scene detection → keyframe extraction → frame OCR → ASR transcript → optional visual captions. Embed: transcript, OCR, keyframe images.
**Why pertinent:** Guidelines: recommended pipeline with scene detection, keyframes, ASR, OCR, captions. Research report: "continua sendo indexação dual: transcrição/ASR e legendas para recall textual, combinadas a embeddings multimodais."
**Status:** ❌ ABSENT
**Implementation:** `ModalityType.VIDEO` declared but: no scene detection, no keyframe extraction, no video loaders, no frame OCR extraction. Zero video processing code.
**Gap severity:** HIGH — same as audio. Video is a declared but unimplemented modality.

### 9.3 OCR with Multiple Backends
**What:** PDF/image → layout detection → OCR/OCR-VLM → block extraction → table/figure detection → layout-aware chunks.
**Why pertinent:** Core multimodal capability. Both reference documents emphasize OCR quality.
**Status:** ✅ FULL
**Implementation:** `src/triple_hybrid_rag/ingestion/ocr.py` → `OCRProcessor`. 5 backends: Qwen3-VL, DeepSeek OCR, LightOnOCR (via local VRAG), Nemotron OCR, GLM OCR. Gundam Tiling for large images. AUTO mode with intelligent document analysis. Quality modes: TINY/SMALL/BASE/LARGE/GUNDAM.

### 9.4 Image Captioning
**What:** Generate descriptive captions for images during ingestion. Store captions as additional searchable text.
**Why pertinent:** Guidelines: "For an image or page, store: raw image reference, OCR text, layout blocks, generated caption, visual embedding, OCR text embedding, caption embedding."
**Status:** ❌ ABSENT
**Implementation:** No image captioning during ingestion. `ChildChunk` has `alt_text` field but it's populated from document metadata, not generated by a model. The OCR pipeline extracts text but doesn't generate visual descriptions.
**Gap severity:** MEDIUM — captions bridge the gap between visual content and text queries. Qwen3-VL can generate captions but this capability isn't exposed in the ingestion pipeline.

### 9.5 Table-Aware Ingestion
**What:** Detect tables in documents, extract structured data, generate summaries + column metadata, store raw table reference.
**Why pertinent:** Guidelines: "embed table summary + columns + important rows, not raw CSV only."
**Status:** ✅ FULL
**Implementation:** `src/triple_hybrid_rag/ingestion/table_aware.py` → `TableData` dataclass with columns, rows, summary. Markdown/HTML/CSV/PDF table detection. Deterministic matcher for deduplication. But: doesn't generate LLM-based table summaries or column-aware embeddings as recommended by guidelines. Table content is extracted but not semantically enriched.

### 9.6 Multiple Representations per Document
**What:** For a single page/image, store: raw image reference, OCR text, layout blocks, generated caption, visual embedding, OCR text embedding, caption embedding.
**Why pertinent:** Guidelines: "Do not rely only on visual embeddings for document retrieval. OCR text and captions are often stronger for exact technical queries."
**Status:** ⚠️ PARTIAL
**Implementation:** `ChildChunk` stores `image_data`, `embedding` (text), `image_embedding`, and `alt_text`. Multiple representations exist. But: no generated captions, no separate OCR text embedding (only one embedding field), no caption embedding.
**Gap severity:** MEDIUM — the infrastructure supports multiple representations but doesn't generate all of them.

---

## PART 10: Graph Knowledge (Deep Research §Grafos)

### 10.1 Microsoft GraphRAG
**What:** Entity/relationship extraction → community detection → hierarchical summaries → graph-enhanced retrieval.
**Why pertinent:** "Knowledge graphs voltaram ao centro do debate porque RAG vetorial puro é frágil para relações explícitas, restrições, temporalidade e multi-hop reasoning."
**Status:** ✅ STRONG (exceeds reference)
**Implementation:** `src/triple_hybrid_rag/graph/` has 20+ modules. Entity extraction (`core/entity_extractor.py`), relation mapping, PuppyGraph Cypher + SQL fallback + Neo4j + TigerGraph adapters. Blind voting protocol, claim chains, contradiction detection, credibility scoring, Granger causality, event sourcing, temporal decay, ontology suggestions, fact promotion, evidence chains.

### 10.2 Neo4j GraphRAG
**What:** Neo4j's official Python GraphRAG package for entity extraction + graph construction + retrieval.
**Why pertinent:** "consolidou um pacote oficial de GraphRAG em Python."
**Status:** ✅ FULL
**Implementation:** `src/triple_hybrid_rag/graph/neo4j_adapter.py` — Neo4j native driver integration.

### 10.3 KG²RAG (Graph-Expanded Chunks)
**What:** Use knowledge graphs to expand and reorganize retrieved chunks, increasing diversity and coherence.
**Why pertinent:** "mostra academicamente como usar grafos para expandir e reorganizar chunks recuperados."
**Status:** ✅ FULL
**Implementation:** Graph retrieval is a native channel in the triple-hybrid pipeline. `PuppyGraphClient` performs entity neighborhood traversal and relation path finding. `SQLGraphFallback` provides SQL-based graph traversal when graph DB is unavailable.

### 10.4 Dual-DB Graph Router
**What:** Route graph queries to PuppyGraph, Neo4j, or SQL fallback per tenant.
**Why pertinent:** Tenant isolation for graph backends.
**Status:** ✅ FULL
**Implementation:** `src/triple_hybrid_rag/graph/backends.py` — per-tenant dispatch.

---

## PART 11: Agentic Patterns (Deep Research §Agentic RAG + Research §Orquestração)

### 11.1 ReAct Agent Loop
**What:** Think → Act → Observe → Continue/Finish loop with structured action parsing.
**Why pertinent:** Foundation of Agentic RAG. Both references consider this the standard pattern.
**Status:** ✅ FULL
**Implementation:** `src/triple_hybrid_rag/retrieval/agentic_rag.py` → `AgenticRAG`. Max 5 iterations, max 10 tool calls. JSON/XML/text action parsing.

### 11.2 Tool Registry with Capability Gates
**What:** Metadata-driven tool registry with handler functions, agent visibility, and capability lifecycle gates.
**Why pertinent:** "seleção disciplinada de ferramentas."
**Status:** ✅ FULL
**Implementation:** `src/triple_hybrid_rag/agents/tool_registry.py` → `ToolRegistry`. Tool categories: RETRIEVAL, SEARCH, GRAPH, WRITE, ADMIN. Capability gate integration.

### 11.3 Tool Sandboxing (Timeout, Limits)
**What:** Per-tool timeout (5s), max output chars (2000), max input chars (4000), max calls (5), sensitive collection control.
**Why pertinent:** "sandboxing de ferramentas, allow-lists."
**Status:** ✅ FULL
**Implementation:** `src/triple_hybrid_rag/policy.py` → `ToolPolicy` + `ToolResourceLimits`.

### 11.4 Budget Enforcement
**What:** Per-query cost tracking for embedding tokens, LLM calls, API calls, candidates, latency. Graceful partial-result degradation.
**Why pertinent:** "limites de custo e iterações."
**Status:** ✅ FULL
**Implementation:** `src/triple_hybrid_rag/policy.py` → `BudgetEnforcer`. `RuntimeBudget` with hard caps: max_total_candidates (120), max_agent_steps (5), max_llm_calls (2), max_api_calls (8), max_latency_ms (5000).

### 11.5 Multi-Agent Workforce
**What:** Deterministic task routing to specialized sub-agents (CODE, SEARCH, DOCUMENT, MULTIMODAL).
**Why pertinent:** "Workforce agents."
**Status:** ✅ FULL
**Implementation:** `src/triple_hybrid_rag/agents/workforce.py` → `Workforce` with 4 task types.

### 11.6 Adversarial Synthesis Protocol
**What:** 4-phase agent debate: PRESENT → CHALLENGE → BRIDGE → SYNTHESIZE.
**Why pertinent:** Quality improvement through adversarial review.
**Status:** ✅ FULL
**Implementation:** `src/triple_hybrid_rag/agents/adversarial.py` → `AdversarialProtocol`.

### 11.7 Bias Calibration (Brier Scores)
**What:** Track per-agent confidence calibration using Brier scores. Auto-correct ±20% guardrails.
**Why pertinent:** Prevents overconfident agents from dominating.
**Status:** ✅ FULL
**Implementation:** `src/triple_hybrid_rag/agents/bias_system.py` → `BiasSystem` + `BrierCalibration`.

### 11.8 Autonomous Orchestration Loop
**What:** Planning → Fetch → Extract → Write loop with gap queuing for long-running autonomous tasks.
**Why pertinent:** "Orchestration Loop."
**Status:** ✅ FULL
**Implementation:** `src/triple_hybrid_rag/agents/orchestration_loop.py` → `OrchestrationLoop`.

### 11.9 Checkpointing (LangGraph)
**What:** Save agent state for resumption after interruption or error.
**Why pertinent:** Production reliability for long-running agent tasks.
**Status:** ✅ FULL
**Implementation:** `src/triple_hybrid_rag/retrieval/agentic_rag_checkpointing.py` — LangGraph checkpointing.

### 11.10 MCP Protocol
**What:** Model Context Protocol for standardized tool/context integration.
**Why pertinent:** Research report: "Anthropic MCP + Managed Agents — padroniza conexão com ferramentas e fontes."
**Status:** ✅ FULL
**Implementation:** `src/triple_hybrid_rag/mcp_adapter.py`, `src/triple_hybrid_rag/mcp_contract.py`, `src/triple_hybrid_rag/mcp/` directory. Read-only tools adapter with max limits (top_k, chunk_bytes, graph_depth).

---

## PART 12: Evaluation (Deep Research §Avaliação + Guidelines §20)

### 12.1 NDCG, MRR, Recall@k, Precision@k
**What:** Standard Information Retrieval metrics.
**Why pertinent:** Research report: "Recall@k / nDCG@10 / MRR para retrieval."
**Status:** ✅ FULL
**Implementation:** `src/triple_hybrid_rag/evaluation/metrics.py` → `RetrievalMetrics` with NDCG@5/10/20, MRR, Recall@5/10/20, Precision@5/10/20, F1@5/10/20, Hit Rate, latency p50/p90/p99.

### 12.2 Faithfulness, Answer Relevance, Citation Correctness
**What:** LLM-as-Judge scoring of generated answers.
**Why pertinent:** Research report: "faithfulness, answer relevance e citation correctness para geração."
**Status:** ✅ FULL
**Implementation:** `src/triple_hybrid_rag/evaluation/judge.py` → `LLMJudge`. `judge_faithfulness()` (supported/unsupported claims), `judge_relevance()` (0-4 scale), pairwise comparison.

### 12.3 Negative Rejection & Abstention F1
**What:** Measure how well the system rejects unanswerable queries and how often it correctly abstains.
**Why pertinent:** Research report: "negative rejection e abstention F1."
**Status:** ⚠️ PARTIAL
**Implementation:** `EvalThresholds` tracks `max_abstention_rate` but no dedicated `abstention_f1` or `rejection_recall` metric. Abstention at runtime is scaffold-only (`research.abstain_clarify_policy`).
**Gap severity:** HIGH — without these metrics, you can't measure if the system is over-generating for unanswerable queries.

### 12.4 Latency p50/p95/p99 & Cost per Query
**What:** Performance and cost tracking.
**Why pertinent:** "latência p50/p95/p99; custo por consulta."
**Status:** ✅ FULL
**Implementation:** Tracked in `RetrievalMetrics` and `ObservabilityEvent.cost_usd`.

### 12.5 Robustness to Noise, Conflicting Documents, Irrelevant Chunks
**What:** Test retrieval/generation quality under adversarial or degraded conditions.
**Why pertinent:** Research report: "robustez a ruído, documentos conflitantes, chunks irrelevantes e ataques de prompt injection."
**Status:** ❌ ABSENT
**Implementation:** No noise injection testing. No benchmark for retrieval under document corruption or conflicting evidence. The RGB benchmark is not implemented.
**Gap severity:** MEDIUM — important for production reliability but not a blocking gap.

### 12.6 BEIR / MTEB / MMTEB Benchmarks
**What:** Standardized zero-shot retrieval benchmarks.
**Why pertinent:** Research report: "BEIR consolidou-se como benchmark de generalização zero-shot."
**Status:** ❌ ABSENT
**Implementation:** No integration with these benchmarks. Custom eval suite only.
**Gap severity:** LOW — custom evals cover the same metrics. Standard benchmarks are nice-to-have for comparing against published results.

### 12.7 DocVQA / ChartQA / OCRBench v2 / MMMU
**What:** Multimodal document understanding and visual reasoning benchmarks.
**Why pertinent:** "para retrieval multimodal instruído."
**Status:** ❌ ABSENT
**Implementation:** No multimodal benchmark integration.
**Gap severity:** LOW-MEDIUM — relevant once visual retrieval is more developed.

### 12.8 RAGAS Framework
**What:** RAG Assessment framework with automated context relevance, faithfulness, and answer relevance metrics.
**Why pertinent:** Research report: "RAGAs e ARES se consolidaram como frameworks de avaliação automatizada."
**Status:** ⚠️ PARTIAL
**Implementation:** Custom `LLMJudge` mirrors RAGAS-style evaluation with custom prompts. RAGAS library is not used directly.
**Gap severity:** LOW — the custom implementation covers the same metrics.

### 12.9 Release-Gate Evaluation Harness
**What:** Automated evaluation with quality thresholds that gates feature promotion.
**Why pertinent:** Production discipline for feature releases.
**Status:** ✅ FULL
**Implementation:** `src/triple_hybrid_rag/evaluation/harness.py` → `EvaluationHarness`. 9 thresholds: recall, NDCG, MRR, citation precision, abstention rate, p95 latency, cost, faithfulness, security regressions.

---

## PART 13: Serving Infrastructure (Guidelines §1, §19)

### 13.1 vLLM Runtime Integration
**What:** High-throughput LLM serving with PagedAttention, continuous batching, chunked prefill, prefix caching. Guidelines recommend vLLM for main local LLM, high-throughput embeddings, text rerankers, multimodal rerankers.
**Why pertinent:** Guidelines: "Use vLLM for high-throughput embedding/rerank serving." vLLM is present in 70% of the guidelines' deployment commands.
**Status:** ⚠️ DOCS ONLY
**Implementation:** vLLM referenced in 6 documentation/script files. Zero Python SDK imports in source code. The codebase calls OpenAI-compatible API endpoints at `rag_embed_api_base` / `rag_rerank_api_base`. This means vLLM (or any compatible server) must be run separately. No `vllm` package import, no in-process serving, no model download/management.
**Gap severity:** MEDIUM — the runtime-agnostic design is valid, but the guidelines recommend specific runtime-aware model selection (e.g., Qwen3-Reranker-0.6B on vLLM for hot path). Without vLLM SDK integration, you can't programmatically start/stop/swap models.

### 13.2 llama.cpp Runtime Integration
**What:** GGUF-first local inference with quantization, CPU/GPU mixed inference. For OCR GGUF, lightweight embeddings, low-resource deployment.
**Why pertinent:** Guidelines: "Use llama.cpp when GGUF support, local simplicity, quantization, and low-resource deployment matter."
**Status:** ⚠️ DOCS ONLY
**Implementation:** Zero llama.cpp imports. Ollama adapter (`core/ollama_adapter.py`) provides a proxy layer but llama.cpp is not directly integrated. OCR GGUF models referenced in guidelines (GLM-OCR-GGUF, Qianfan-OCR-GGUF) are not loadable through the codebase.
**Gap severity:** MEDIUM — the guidelines' OCR GGUF strategy (llama.cpp for OCR when simplicity matters) is impossible without llama.cpp bindings.

### 13.3 Hugging Face TEI
**What:** Hugging Face Text Embeddings Inference — efficient serving of embeddings and rerankers with air-gapped option.
**Why pertinent:** "fornece serving eficiente de embeddings e rerankers, inclusive com opção air-gapped."
**Status:** ❌ ABSENT
**Implementation:** Not referenced.
**Gap severity:** LOW — covered by OpenAI-compatible API abstraction.

### 13.4 TensorRT-LLM
**What:** NVIDIA's optimized LLM inference runtime with aggressive optimizations.
**Why pertinent:** "o caminho mais forte para inferência de LLMs em NVIDIA com otimizações agressivas."
**Status:** ❌ ABSENT
**Implementation:** Not referenced.
**Gap severity:** LOW — niche, NVIDIA-specific.

### 13.5 Embedding Cache (Content Hash + Model Version)
**What:** Cache embeddings keyed by content hash AND model version. Invalidate when source, parser, chunker, embedding model, or reranker changes.
**Why pertinent:** Guidelines: "Cache embeddings by content hash + model version. Invalidate when source content, parser version, chunker version, embedding model, or reranker model changes."
**Status:** ⚠️ PARTIAL
**Implementation:** `src/triple_hybrid_rag/core/embedding_cache.py` → `EmbeddingCache` with SHA256 content hashing. Memory (100k entries) + Redis backends. But: cache key is content hash only, not `content_hash + model_version`. Model version is not tracked as a cache invalidation signal.
**Gap severity:** MEDIUM — if you swap embedding models (e.g., Qwen3 → BGE-M3), cached embeddings become stale but won't be invalidated.

### 13.6 Rerank Result Cache
**What:** Cache reranker scores by `query_hash + candidate_IDs + reranker_version`.
**Why pertinent:** Guidelines: "Cache rerank results for repeated queries."
**Status:** ❌ ABSENT
**Implementation:** `QueryCache` caches full retrieval results, not specifically reranker scores. No separate rerank result cache.
**Gap severity:** LOW — `QueryCache` covers most of this. Dedicated rerank cache would be a micro-optimization.

### 13.7 Utility LLM (Qwen3-1.7B / 0.6B Instruct)
**What:** Small local LLM for pipeline tasks: entity extraction, relation extraction, query expansion, document classification, chunk labeling, metadata extraction. Guidelines: "Qwen3-1.7B-Instruct on vLLM for accurate utility. Qwen3-0.6B-Instruct for hot path."
**Why pertinent:** Guidelines: "Use a lightweight instruct model for pipeline tasks." This offloads expensive GPT calls to a small local model.
**Status:** ❌ ABSENT
**Implementation:** All NER, relation extraction, query expansion, and HyDE generation go through GPT-5 or GPT-4o-mini (configurable via `rag_ner_model`, `rag_hyde_model`, `rag_query_expansion_model`). No local utility LLM option. The Ollama adapter exists but isn't wired as a utility LLM backend.
**Gap severity:** HIGH — this is a major cost optimization gap. The guidelines explicitly recommend offloading ~80% of pipeline LLM calls to a 0.6B-1.7B local model. Currently every entity extraction and query expansion call costs GPT API credits.

### 13.8 Thinking/Reasoning Disabled by Default
**What:** Disable chain-of-thought/thinking for high-throughput extraction tasks. Only enable for ambiguous/complex cases.
**Why pertinent:** Guidelines: "Disable thinking/reasoning by default. Reasoning usually hurts high-throughput extraction."
**Status:** ⚠️ PARTIAL
**Implementation:** `rag_ner_reasoning_effort` is configurable (default `low`) but there's no explicit policy to disable thinking for extraction tasks. The NER model defaults to GPT-5 which may reason by default.
**Gap severity:** LOW — configurable but no policy enforcement.

### 13.9 Structured Output (JSON Schema + Guided Decoding)
**What:** temperature=0, JSON schema constraints, short max_tokens, validation layer, retry/repair path.
**Why pertinent:** Guidelines: "do not ask the model to 'return JSON' without constraints."
**Status:** ⚠️ PARTIAL
**Implementation:** `src/triple_hybrid_rag/core/structured_output.py` uses Instructor for Pydantic response model validation. But: not all extraction tasks use structured output. Entity extraction in `entity_extractor.py` uses raw LLM calls with prompt-based JSON parsing.
**Gap severity:** LOW-MEDIUM — Instructor is integrated but not universally applied.

---

## PART 14: Security & Compliance (Deep Research §Produção, deployment)

### 14.1 Prompt Injection Defense
**What:** Detect and block prompt injection attacks where malicious document content overrides system instructions.
**Why pertinent:** Research report: "OWASP consolidou riscos como prompt injection, insecure output handling." "separação entre instruções de sistema e conteúdo recuperado."
**Status:** 🔬 SCAFFOLD ONLY
**Implementation:** `capabilities.py` registers `research.rag_extraction_defenses` in SCAFFOLD_ONLY state. No runtime injection detection. No instruction-content separation. No input sanitization for retrieved documents.
**Gap severity:** CRITICAL — this is the OWASP #1 risk for LLM applications. Agentic RAG with tool use is especially vulnerable. The codebase has tool sandboxing but no injection defense for the LLM prompt itself.

### 14.2 Insecure Output Handling
**What:** Validate LLM outputs before passing to tools, database, or users.
**Why pertinent:** OWASP risk #2. Prevents tool misuse and data leakage.
**Status:** ⚠️ PARTIAL
**Implementation:** `ToolPolicy` enforces tool call limits and sandboxing. `RetrievalService` has safety filtering. But no explicit output validation layer between LLM → downstream consumption.
**Gap severity:** MEDIUM — tool sandboxing provides some protection but doesn't cover all output paths.

### 14.3 PII Masking
**What:** Detect and mask/redact personally identifiable information at ingestion and response time.
**Why pertinent:** "masking de PII." Essential for LGPD/GDPR compliance.
**Status:** ❌ ABSENT
**Implementation:** `observability.py` has secret redaction (API keys, tokens) but no PII detection or masking. No integration with Presidio, spaCy NER for PII, or regex-based PII patterns.
**Gap severity:** HIGH — for production deployment with real-world documents, PII masking is non-negotiable (legal requirement in Brazil under LGPD).

### 14.4 Poisoning / Data Integrity
**What:** Detect poisoned or malicious training/ingestion data that could skew retrieval.
**Why pertinent:** OWASP risk #3. "red teaming com documentos maliciosos."
**Status:** ❌ ABSENT
**Implementation:** No data integrity validation beyond deduplication hashes. No anomaly detection for ingested content. No red teaming framework.
**Gap severity:** MEDIUM — important for production but secondary to injection and PII.

### 14.5 Model DoS Prevention
**What:** Rate limiting, resource caps, and abuse detection to prevent denial-of-service on LLM/embedding endpoints.
**Why pertinent:** OWASP risk #4. Prevents resource exhaustion.
**Status:** ✅ FULL
**Implementation:** `RateLimiter` (per-provider/per-tenant fixed-window buckets), `BudgetEnforcer` (per-query caps), `RAGAbusePolicy` (extraction pattern detection), provider policies with RPM/TPM limits.

### 14.6 Supply-Chain Security
**What:** Verify model provenance, dependency integrity, and provider chain-of-trust.
**Why pertinent:** OWASP risk #5. Prevents compromised model supply chains.
**Status:** ❌ ABSENT
**Implementation:** No model signature verification. No dependency provenance checks for ML models. `provider_secrets.py` handles API keys but not model integrity.
**Gap severity:** LOW — primarily relevant for custom fine-tuned models, not API-based providers.

### 14.7 Excessive Agency
**What:** Limit agent autonomy: bounded tools, human-in-the-loop for dangerous actions, confirmation gates.
**Why pertinent:** OWASP risk #6. Prevents autonomous agents from causing harm.
**Status:** ✅ FULL
**Implementation:** `ToolPolicy` (per-tool limits), `BudgetEnforcer` (per-query caps), `MaxIterations` (5), `MaxToolCalls` (10), sensitive collection tool blocking.

### 14.8 Secrets Redaction in Observability
**What:** Strip API keys, tokens, and secrets from logs, traces, and audit events.
**Why pertinent:** Prevents credential leakage in production logs.
**Status:** ✅ FULL
**Implementation:** `observability.py` → `RedactedObservabilityService`. `SECRET_PATTERN` regex for bearer tokens, sk-*, jina_*, api_key patterns. Deterministic `stable_hash()` redaction before persistence.

### 14.9 Tenant Isolation
**What:** Prevent cross-tenant data access in multi-tenant deployments.
**Why pertinent:** Core security requirement for multi-tenant RAG.
**Status:** ✅ FULL
**Implementation:** `TenantPolicyService.assert_tenant_scope()`, `assert_tenant_match()`, `store_namespace()`. All retrieval and ingestion paths are tenant-scoped.

### 14.10 SSRF Protection
**What:** Prevent web fetcher from accessing internal network resources (localhost, metadata endpoints, private IPs).
**Why pertinent:** Prevents web search/web fetch features from becoming attack vectors.
**Status:** ✅ FULL
**Implementation:** `src/triple_hybrid_rag/web/fetcher.py` → `_validate_fetch_url()` blocks: localhost, metadata endpoints (169.254.169.254), loopback, private, link-local, multicast, reserved IP ranges.

---

## PART 15: Observability & Production (Guidelines §21-22 + Research §Produção)

### 15.1 OpenTelemetry Tracing
**What:** Distributed tracing with spans for each pipeline stage.
**Why pertinent:** Research report: "trilhas de observabilidade." "tracing."
**Status:** ❌ INTENTIONAL (SDK-free approach)
**Implementation:** `src/triple_hybrid_rag/observability.py` → `TraceSpanRecord`, `trace_span()` context manager, `QueryTrace` with steps. SDK-free, local-only, no OpenTelemetry dependency. `langfuse_host`/`langfuse_public_key`/`langfuse_secret_key` config fields exist but are not wired into observability.
**Gap severity:** LOW — custom observability is comprehensive. OpenTelemetry would be needed for integration with existing observability stacks (Grafana, Jaeger, Datadog).

### 15.2 Prometheus Metrics
**What:** Counters, gauges, histograms with `/metrics` endpoint.
**Why pertinent:** Standard production monitoring interface.
**Status:** ✅ FULL
**Implementation:** `src/triple_hybrid_rag/prometheus_metrics.py` → Dependency-free in-memory registry. `Counter`, `Gauge`, `Histogram` with Prometheus text format. FastAPI integration. Pre-defined metrics: requests, retrieval latency, cache hits/misses, circuit breaker state.

### 15.3 Full Pipeline Logging
**What:** Log: query, expansions, retrieval candidates (source/channel), fusion ranks, reranker scores, selected context, generated answer, citations, latency per stage, model versions.
**Why pertinent:** Guidelines: "Store enough provenance to debug: Why was this chunk retrieved? Why did this candidate outrank that candidate? Which model version embedded this chunk?"
**Status:** ✅ FULL
**Implementation:** `ObservabilityEvent` captures tenant_id, trace_id, query (redacted), duration_ms, cost_usd. `RetrievalService` logs every pipeline stage with metadata. `SpanContext` for component-level tracing. `ObservabilityService` builds full `QueryTrace` objects from recorded events.

### 15.4 Model Version Tracking
**What:** Track which model version created each embedding/OCR/entity extraction.
**Why pertinent:** Guidelines: "Which model version embedded this chunk? Which parser created this OCR text?"
**Status:** ⚠️ PARTIAL
**Implementation:** `rag_embed_model` and `rag_rerank_model` are stored in config but not embedded in chunk metadata at ingestion time. `ObservabilityEvent` captures runtime config but individual chunks don't carry their embedding model version.
**Gap severity:** LOW-MEDIUM — needed for cache invalidation and debugging stale embeddings.

### 15.5 Circuit Breaker
**What:** Automatically disable failing providers to prevent cascading failures.
**Why pertinent:** Production resilience pattern.
**Status:** ⚠️ PARTIAL
**Implementation:** Prometheus metric `TRIPLE_HYBRID_RAG_CIRCUIT_BREAKER_STATE` exists. But no actual circuit breaker implementation found. The metric tracks state but nothing changes it.
**Gap severity:** LOW — rate limiting and retry logic provide partial coverage.

### 15.6 Drift Detection
**What:** Monitor distribution changes in query language, entity types, document sources over time.
**Why pertinent:** Research report: "drift de distribuição de idioma, entidade e tipo documental."
**Status:** ❌ ABSENT
**Implementation:** No distribution drift monitoring. No baseline snapshots for entity frequency, language distribution, or document type ratios.
**Gap severity:** LOW-MEDIUM — important for long-running production systems to catch silent degradation.

### 15.7 Governance (Doctor, Lint, Graph-Check)
**What:** Read-only CLI tools for system health: config validation, dependency checks, endpoint probing, graph integrity, provenance integrity.
**Why pertinent:** Production operations tooling.
**Status:** ✅ FULL
**Implementation:** `src/triple_hybrid_rag/governance/` with 7 CLI commands. `ConfigGovernance` with 23 validation rules. Read-only SQL guard. Structured `GovernanceReport` with findings, severity, exit codes.

### 15.8 Feature Lifecycle Registry
**What:** Track every feature from ABSENT → SCAFFOLD_ONLY → IMPLEMENTED_DISABLED → IMPLEMENTED_GATED → PRODUCTION_READY. Eval gates required for promotion.
**Why pertinent:** Discipline for production feature management.
**Status:** ✅ FULL
**Implementation:** `src/triple_hybrid_rag/capabilities.py` → `CAPABILITY_REGISTRY` with 27+ capabilities. `CapabilityResolution` for deterministic enable/disable. `transition_lifecycle_state()` validates sequential progression. `RollbackManager` for safe disablement.

---

## PART 16: Deployment Defaults (Guidelines §19)

### 16.1 vLLM Text Embedding Server
**What:** `vllm serve Qwen/Qwen3-Embedding-4B --task embed --dtype auto --max-model-len 8192`
**Status:** ❌ ABSENT — command exists only in guidelines/docs, not in code.
**Gap:** Should be a `Makefile` target or `scripts/serve_embed.sh`.

### 16.2 vLLM Text Reranker Server
**What:** `vllm serve Qwen/Qwen3-Reranker-0.6B --task score --dtype auto`
**Status:** ❌ ABSENT — same as above.
**Gap:** Should be a `scripts/serve_rerank.sh`.

### 16.3 vLLM Multimodal Embedding Server
**What:** `vllm serve Qwen/Qwen3-VL-Embedding-8B --trust-remote-code --max-model-len 32768`
**Status:** ❌ ABSENT — same.

### 16.4 vLLM Multimodal Reranker Server
**What:** `vllm serve Qwen/Qwen3-VL-Reranker-8B --runner pooling --trust-remote-code`
**Status:** ❌ ABSENT — same.

### 16.5 llama.cpp Embeddings Server
**What:** `llama-server -m embedding-model.gguf --embeddings --pooling mean`
**Status:** ❌ ABSENT — command only in guidelines, no deployment scripts.

### 16.6 llama.cpp Reranker Server
**What:** `llama-server -m bge-reranker-v2-m3.gguf --embedding --pooling rank --rerank`
**Status:** ❌ ABSENT — same.

### 16.7 llama.cpp OCR Server
**What:** `llama-server -hf ggml-org/GLM-OCR-GGUF:Q8_0`
**Status:** ❌ ABSENT — same.

### 16.8 Utility LLM Server
**What:** Guidelines: `vllm serve Qwen/Qwen3-1.7B-Instruct` for pipeline tasks.
**Status:** ❌ ABSENT — no utility LLM deployment pattern. GPT-5 used for everything.

---

## Summary: Gap Severity Matrix

### CRITICAL (3 items)
| # | Feature | Why Critical |
|---|---------|-------------|
| 1 | **BGE-M3 Embedding Model** | Most-recommended model across both references. Unifies dense+sparse+multi-vector with multilingual support. No path to use it. |
| 2 | **Contextual Retrieval** | Anthropic pattern with documented large reduction in retrieval failures. Chunks embedded without document context. Low implementation cost, high impact. |
| 3 | **Prompt Injection Defense** | OWASP #1 risk. Agentic RAG with tools is especially vulnerable. Scaffold-only. |

### HIGH (11 items)
| # | Feature | Why High |
|---|---------|---------|
| 4 | **ColPali Visual-First Retrieval** | #1 recommendation for rich PDFs. Infrastructure exists but no ColPali pipeline. |
| 5 | **Language Detection + Multilingual Pipeline** | Zero language awareness. Critical for any non-English corpus. |
| 6 | **Qwen3-Embedding Text Models (0.6B/4B/8B)** | Guidelines' budget strategy depends on these. Currently all embeddings go through a single 2B VL model. |
| 7 | **Qwen3-Reranker 0.6B (Hot Path)** | Essential for cost-effective high-throughput reranking. Missing completely. |
| 8 | **Answerability / Abstention Detection** | Core pipeline component in research report. Scaffold-only. Without it, system hallucinates on unanswerable queries. |
| 9 | **Audio Ingestion Pipeline** | Declared modality (AUDIO) with zero implementation. Critical for meeting/podcast/call RAG. |
| 10 | **Video Ingestion Pipeline** | Declared modality (VIDEO) with zero implementation. |
| 11 | **PII Masking** | Legal requirement (LGPD). Zero implementation. |
| 12 | **Utility LLM (0.6B-1.7B Local)** | Major cost optimization gap. Every pipeline LLM call costs GPT credits. |
| 13 | **Negative Rejection / Abstention Metrics** | Can't measure hallucination-on-unanswerable without these metrics. |
| 14 | **embedding_text vs text Distinction** | Guidelines' core recommendation for contextual embeddings. Chunks have one `text` field, no enriched `embedding_text`. |

### MEDIUM (18 items)
- LayoutLMv3 layout-aware encoder
- RAPTOR hierarchical summarization
- Modality-specific chunk sizes
- Modality-specific reranking dispatch
- Reranking budgets per modality
- BGE-Reranker-v2-m3
- ColBERTv2/PLAID late interaction
- Modality-specific context expansion
- Image captioning during ingestion
- Multiple representations per document (caption embedding)
- Noise robustness testing
- vLLM/llama.cpp SDK integration
- Embedding cache with model version keys
- Structured output universal application
- Insecure output handling hardening
- LLM-as-reranker (Stage 2) modality awareness
- Donut/Nougat OCR-free parsers (niche)
- 7-index architecture (separate per-modality indexes)

### LOW (30 items)
- Cloud OCR services (Azure/GCP/AWS)
- Alternative vector DBs (FAISS, Milvus, Weaviate, OpenSearch, Pinecone)
- Alternative embedding models (SigLIP, ImageBind, CLAP, E5, OpenAI)
- Alternative rerankers (Cohere, Pinecone)
- TEI/TensorRT-LLM serving runtimes
- Standard benchmark integration (BEIR/MTEB/RAGAS)
- Circuit breaker implementation
- Drift detection
- Supply-chain security
- Dedicated rerank result cache
- Server deployment scripts
- + others (see individual entries above)

---

## Top 5 Implementation Priorities (Highest ROI)

1. **Contextual Retrieval** — Add `embedding_text` field enriched with document title, heading path, and chunk type. Re-embed existing chunks. ~2 days of work, massive recall improvement.

2. **BGE-M3 Support** — Add BGE-M3 as a local embedding provider. Provides dense+sparse+multi-vector from one model. Enables multilingual retrieval. ~3-5 days.

3. **Utility LLM** — Wire Ollama adapter as a configurable utility LLM backend for NER, query expansion, HyDE generation. Offload ~80% of GPT calls to local 1.7B model. ~2-3 days, significant cost reduction.

4. **Answerability Detection** — Implement runtime `answerability_classifier()` that checks if retrieved context is sufficient and abstains if not. Promotes `research.abstain_clarify_policy` from scaffold to implemented. ~2-3 days.

5. **PII Masking** — Integrate Presidio or spaCy NER for PII detection at ingestion time. Mask/redact before storage. Legal requirement for production. ~3-5 days.
