# RAG Embedding & Reranking Pipeline Guidelines

**Date:** 2026-06-08  
**Purpose:** Consolidated engineering guideline for building high-throughput embedding and reranking pipelines across text, code, OCR, images, video, audio, and tables.  
**Primary target runtime:** local inference stack using **vLLM**, **llama.cpp**, and auxiliary parsing/OCR/ASR tools.

---

## 0. Executive Summary

For a serious local RAG system, do **not** rely on one universal model or one universal chunking/retrieval method.

Use a layered architecture:

```text
Parse / normalize data
→ structure-aware chunking
→ modality-specific embeddings
→ hybrid first-stage retrieval
→ modality-aware reranking
→ context expansion
→ final answer/model tool use
```

The most important design rules:

```text
1. Use vLLM for high-throughput embedding/rerank serving.
2. Use llama.cpp for GGUF-first local OCR and lightweight embeddings when simplicity matters.
3. Use text embeddings for text, code summaries, OCR text, transcripts, captions, and table summaries.
4. Use multimodal embeddings for images, screenshots, visual documents, diagrams, charts, and video keyframes.
5. Use ASR transcripts for audio RAG; do not start with raw audio embeddings unless searching sounds/music/events.
6. Use AST/symbol-aware chunking for code.
7. Use layout-aware chunking for OCR/PDFs.
8. Use parent-child chunks for retrieval precision + answer context.
9. Use text rerankers for text/code/OCR/transcripts/table summaries.
10. Use multimodal rerankers only for top visual candidates.
11. Disable reasoning/thinking by default for high-throughput utility tasks.
12. Escalate to larger/reasoning models only for ambiguous or complex cases.
```

---

## 1. Runtime Policy

### 1.1 vLLM

Use **vLLM** when throughput, batching, and concurrent inference are key.

Best suited for:

```text
- main local LLM serving
- high-throughput embeddings
- text rerankers
- multimodal rerankers
- HF-format models
- OpenAI-compatible APIs
- batch/concurrent scoring
```

Default policy:

```text
Use vLLM for:
  - Qwen3-Embedding
  - BGE-M3
  - Qwen3-Reranker
  - BGE/GTE/Nemotron rerankers
  - Qwen3-VL-Embedding
  - Qwen3-VL-Reranker
  - Nemotron VL Embed/Rerank
```

### 1.2 llama.cpp

Use **llama.cpp** when GGUF support, local simplicity, quantization, and low-resource deployment matter.

Best suited for:

```text
- GGUF OCR models
- local CPU/GPU mixed inference
- lightweight embedding models
- simple local rerank with GGUF rerankers
- low VRAM / portable environments
```

Default policy:

```text
Use llama.cpp for:
  - LightOnOCR / GLM-OCR / DeepSeek-OCR GGUF
  - Qianfan-OCR GGUF
  - BGE-M3 GGUF
  - Nomic Embed GGUF
  - E5 GGUF
  - Qwen3-Embedding GGUF
  - bge-reranker-v2-m3 GGUF
```

### 1.3 Transformers

Use **Transformers** as a fallback/prototyping layer.

Best suited for:

```text
- unsupported architectures
- research experiments
- custom preprocessing
- custom model code
- auxiliary models
- OCR/ASR/VLM tests before productionizing
```

Do **not** use raw `transformers.generate()` as your main high-throughput serving runtime unless the workload is small or the model is unsupported elsewhere.

---

## 2. Model Support Policy

Use this classification:

```text
SAFE:
  Official runtime documentation, official model card, official recipe, or official GGUF exists.

CONDITIONAL:
  Architecture appears supported, but exact repo/version/GGUF/serve command is unclear.

AVOID FOR PRODUCTION FIRST PASS:
  Community-only conversion, broken conversion reports, no official serve path, or uncertain model architecture.
```

Do not put a model into production just because it “loads in Transformers.” For vLLM or llama.cpp, require one of:

```text
- official vLLM supported-models entry
- official vLLM recipe
- official model card with vLLM example
- official llama.cpp docs support
- official ggml-org GGUF repository
- maintainer-provided GGUF repository
```

---

## 3. Recommended Model Lists

### 3.1 vLLM Safe/Preferred Models

#### OCR / Vision OCR

Recommended vLLM OCR/VLM OCR candidates:

```text
- Qianfan-OCR
- GLM-OCR
- HunyuanOCR
- PaddleOCR-VL
- DeepSeek-OCR
- Qwen3-VL / Qwen2.5-VL for general visual OCR-style tasks
```

Use OCR-specific models when the task is document parsing. Use Qwen-VL style models when the task is general visual understanding, screenshot reasoning, or UI reasoning.

#### Embeddings

Recommended vLLM text embeddings:

```text
- Qwen3-Embedding-0.6B
- Qwen3-Embedding-4B
- Qwen3-Embedding-8B
- BGE-M3
- BGE-large
- E5 / multilingual-E5
- GTE-family embeddings
```

Recommended vLLM multimodal embeddings:

```text
- Qwen3-VL-Embedding
- NVIDIA Llama Nemotron Embed-VL
```

#### Rerankers

Recommended vLLM text rerankers:

```text
- Qwen3-Reranker-0.6B
- Qwen3-Reranker-4B
- Qwen3-Reranker-8B
- bge-reranker-v2-m3
- GTE reranker
- Nemotron text reranker, if exact version is confirmed
```

Recommended vLLM multimodal rerankers:

```text
- Qwen3-VL-Reranker
- NVIDIA Llama Nemotron Rerank-VL
- Jina multimodal rerankers, if exact serving path is confirmed
```

### 3.2 llama.cpp Safe/Preferred Models

#### OCR

Recommended llama.cpp OCR models:

```text
- GLM-OCR-GGUF
- Qianfan-OCR-GGUF
- DeepSeek-OCR-GGUF
- LightOnOCR GGUF, if exact GGUF is available
- Dots.OCR GGUF, if exact GGUF is available
- HunyuanOCR GGUF, if exact GGUF is available
```

#### Embeddings

Recommended llama.cpp embeddings:

```text
- Qwen3-Embedding-0.6B-GGUF
- Qwen3-Embedding-4B-GGUF
- Qwen3-Embedding-8B-GGUF
- BGE-M3 GGUF
- Nomic Embed GGUF
- E5 / multilingual-E5 GGUF
- EmbeddingGemma 300M GGUF
```

#### Rerankers

Recommended llama.cpp rerankers:

```text
- bge-reranker-v2-m3 GGUF
- Qwen3-Reranker GGUF only if using a known working conversion
```

Policy:

```text
Do not use random Qwen3-Reranker GGUF builds in production without validating scores.
Some community conversions may be broken or missing classification-head tensors.
```

---

## 4. Embedding Pipeline Design

### 4.1 Core Principle

Do not embed raw source files blindly. Embed **normalized, contextualized evidence units**.

A good embedding unit contains:

```text
- clean content
- document/source title
- heading path
- chunk type
- modality
- page/line/timestamp metadata
- concise contextual header
```

Example embedding text:

```text
Document: ADE9000 Datasheet
Section: Register Map > Waveform Buffer
Chunk type: table_summary
Page: 42

This chunk describes waveform buffer register configuration, sampling behavior,
and related current/voltage channel fields.

Content:
...
```

### 4.2 Store Separate Text and Embedding Text

Always distinguish:

```text
text:
  clean chunk content shown to the final answer model

embedding_text:
  context-enriched representation used only for embeddings/search
```

Do not pollute final answer context with excessive artificial headers unless useful.

### 4.3 Recommended Embedding Indexes

Use multiple indexes:

```text
text_embedding_index:
  docs, OCR text, transcripts, captions, summaries

code_embedding_index:
  symbols, signatures, summaries, selected code snippets

image_embedding_index:
  screenshots, diagrams, figures, scanned docs, keyframes

table_embedding_index:
  table summaries, columns, important rows

keyword_index:
  BM25 / full-text / trigram / exact identifiers

symbol_index:
  code symbols, functions, classes, files

graph_index:
  entities, relations, dependencies
```

### 4.4 Embedding Model Selection

Default:

```text
Text:
  Qwen3-Embedding-4B or 8B for quality
  Qwen3-Embedding-0.6B for speed
  BGE-M3 for robust multilingual baseline

Images / visual docs:
  Qwen3-VL-Embedding
  Nemotron Embed-VL

Code:
  text/code embedding over AST chunks + summaries
  Qwen3-Embedding or BGE-M3 is acceptable
  add exact symbol/BM25 search because embeddings alone are weak for code

Audio:
  ASR transcript → text embedding
  raw audio embedding only for non-speech search

Video:
  transcript embeddings
  OCR-on-keyframe embeddings
  keyframe/image embeddings
  captions
```

### 4.5 Embedding Storage Schema

Recommended table:

```sql
CREATE TABLE rag_chunks (
  id TEXT PRIMARY KEY,
  source_id TEXT NOT NULL,
  parent_chunk_id TEXT,
  modality TEXT NOT NULL,
  chunk_type TEXT NOT NULL,
  text TEXT NOT NULL,
  embedding_text TEXT NOT NULL,
  heading_path JSON,
  metadata JSON,
  token_count INTEGER,
  page_start INTEGER,
  page_end INTEGER,
  line_start INTEGER,
  line_end INTEGER,
  timestamp_start REAL,
  timestamp_end REAL,
  bbox JSON,
  content_hash TEXT,
  parser_version TEXT,
  embedding_model TEXT,
  created_at TIMESTAMP
);
```

Vector fields can be stored in a vector DB, PostgreSQL/pgvector, LanceDB, Qdrant, Milvus, Vespa, or another vector store.

---

## 5. Chunking Policy

### 5.1 Default Chunking Strategy

Use:

```text
structure-aware segmentation
→ parent-child chunks
→ contextual embedding headers
→ modality-specific metadata
```

Do not use only fixed-size token chunks.

### 5.2 Parent-Child Chunking

Store:

```text
Child chunks:
  small retrieval units, usually 150–500 tokens

Parent chunks:
  larger context units, usually section/page/file/class level
```

Retrieval searches child chunks, while final answer context receives parent chunks or expanded local context.

Policy:

```text
Retrieve child → expand to parent before generation.
```

### 5.3 Chunk Sizes

Recommended defaults:

```text
Plain text child:
  250–500 tokens

Plain text parent:
  1200–3000 tokens

Technical docs child:
  150–400 tokens

OCR child:
  layout block / paragraph / page region

Code child:
  function / method / class member

Code parent:
  file / class / module

Tables:
  table summary + row groups + raw table reference

Video:
  scene or 10–60 second clip

Audio:
  VAD/ASR segment or speaker turn
```

### 5.4 Semantic Chunking

Use semantic chunking selectively.

Good for:

```text
- messy text
- transcripts
- OCR without reliable layout
- notes
- articles
```

Avoid as primary method for:

```text
- code
- tables
- register maps
- datasheets with strong structure
- legal docs with section references
```

---

## 6. Code RAG Policy

### 6.1 Use AST/Symbol-Aware Chunking

For code, primary chunk boundaries should come from parsers such as Tree-sitter.

Chunk by:

```text
- function
- class
- method
- interface
- type
- enum
- config block
- test case
- module/file summary
```

Do not rely on generic semantic chunking as the primary method.

### 6.2 Code Chunk Metadata

Store:

```json
{
  "repo": "example-repo",
  "path": "src/rag/chunker.ts",
  "language": "typescript",
  "symbol": "SemanticChunker.buildParentChildChunks",
  "symbol_type": "method",
  "parent_symbol": "SemanticChunker",
  "imports": ["zod", "./types"],
  "exports": ["SemanticChunker"],
  "calls": ["countTokens", "normalizeText"],
  "called_by": [],
  "start_line": 42,
  "end_line": 118,
  "commit": "abc123"
}
```

### 6.3 Embed Code with Context

Embedding text for code should include:

```text
Path: src/rag/chunker.ts
Language: TypeScript
Symbol: SemanticChunker.buildParentChildChunks
Type: method
Summary: Builds child retrieval chunks linked to larger parent chunks.
Imports: zod, ./types

Code:
...
```

### 6.4 Code Retrieval Policy

Use hybrid retrieval:

```text
- exact symbol lookup
- BM25/full-text
- vector search
- dependency graph expansion
- reranking
```

Vector search alone is not enough for code.

---

## 7. OCR and Document Image Policy

### 7.1 OCR Pipeline

Use:

```text
PDF/image
→ layout detection
→ OCR / OCR-VLM
→ block extraction
→ table/figure detection
→ layout-aware chunks
→ text embeddings + optional image embeddings
```

### 7.2 Store Visual Metadata

For OCR blocks:

```json
{
  "page": 3,
  "bbox": [120, 300, 900, 420],
  "block_type": "paragraph",
  "ocr_confidence": 0.93
}
```

### 7.3 Use Multiple Representations

For an image or page, store:

```text
- raw image/page reference
- OCR text
- layout blocks
- generated caption
- visual embedding
- OCR text embedding
- caption embedding
```

Policy:

```text
Do not rely only on visual embeddings for document retrieval.
OCR text and captions are often stronger for exact technical queries.
```

---

## 8. Multimodal Embedding Policy

### 8.1 Images

Use multimodal embeddings for:

```text
- screenshots
- diagrams
- photos
- visual documents
- charts
- UI states
- scanned pages
```

Store:

```json
{
  "image_embedding": "...",
  "ocr_text_embedding": "...",
  "caption_embedding": "...",
  "metadata": {
    "image_type": "diagram|screenshot|photo|chart|document",
    "page": 4,
    "bbox": [120, 80, 900, 600]
  }
}
```

### 8.2 Video

Recommended video pipeline:

```text
video
→ scene detection
→ keyframe extraction
→ frame OCR
→ ASR transcript
→ optional visual captions
→ transcript embeddings
→ OCR embeddings
→ keyframe image embeddings
```

Candidate schema:

```json
{
  "type": "video_clip",
  "video_id": "abc",
  "timestamp_start": 82.4,
  "timestamp_end": 96.0,
  "transcript": "The speaker explains CAN bus wiring.",
  "ocr": "CANH CANL GND 24V",
  "caption": "A wiring diagram is shown on screen.",
  "keyframes": ["frame_82.jpg", "frame_90.jpg"]
}
```

### 8.3 Audio

For speech:

```text
audio
→ VAD
→ ASR
→ diarization
→ transcript chunks
→ text embeddings
```

Use raw audio embeddings only for:

```text
- sound event search
- music similarity
- machine noise detection
- alarm/event detection
- speaker similarity
```

For RAG over spoken content, ASR transcript embeddings are usually the correct default.

---

## 9. Reranking Pipeline Design

### 9.1 Core Principle

Reranking should be **modality-aware**.

Do not send every raw object to one universal reranker.

Use:

```text
retrieve many candidates cheaply
→ normalize candidates into rerankable evidence
→ rerank with cheapest suitable reranker
→ optionally escalate top few to multimodal reranker or verifier
```

### 9.2 Reranking Cascade

Recommended cascade:

```text
Stage 1: Recall
  vector search
  BM25
  symbol search
  metadata filters
  graph/entity lookup
  image/video/audio embedding search

Stage 2: Cheap Fusion
  normalize scores
  reciprocal rank fusion
  deduplicate
  keep top 100–300

Stage 3: Modality-Specific Rerank
  text/code/OCR/transcript/table-summary → text reranker
  image/screenshot/visual-doc/keyframe → multimodal reranker
  video → transcript rerank + keyframe rerank
  audio → transcript rerank

Stage 4: Context Expansion
  child chunk → parent section
  code symbol → file/class/imports
  video clip → surrounding transcript + keyframes
  table summary → raw table
  OCR block → page image

Stage 5: Optional Verifier
  stronger LLM checks top 3–10
```

### 9.3 Text Reranking

Use text rerankers for:

```text
- normal document chunks
- OCR text
- transcripts
- captions
- table summaries
- code summaries
- code excerpts
- metadata
```

Recommended models:

```text
High-throughput:
  Qwen3-Reranker-0.6B
  bge-reranker-v2-m3

Higher quality:
  Qwen3-Reranker-4B
  Qwen3-Reranker-8B
```

### 9.4 Multimodal Reranking

Use multimodal rerankers for:

```text
- images
- screenshots
- diagrams
- charts
- scanned pages
- visual tables
- video keyframes/clips
```

Recommended models:

```text
Qwen3-VL-Reranker
NVIDIA Llama Nemotron Rerank-VL
```

Policy:

```text
Use multimodal reranking only on top visual candidates.
Never use an 8B multimodal reranker as the first reranking stage.
```

### 9.5 Video Reranking

Use:

```text
First:
  text reranker over transcript + OCR + caption

Second:
  multimodal reranker over top keyframes/clips
```

Budget:

```text
text rerank:
  top 50–200 clips

visual rerank:
  top 10–20 clips
```

### 9.6 Audio Reranking

For speech audio:

```text
ASR transcript → text reranker
```

For non-speech audio:

```text
audio embedding/classifier recall
→ convert result to text description
→ text rerank if needed
```

### 9.7 Code Reranking

Rerank compact symbol representations, not entire files.

Example rerank input:

```text
Path: src/rag/chunker.ts
Symbol: SemanticChunker.buildParentChildChunks
Type: method
Summary: Builds child retrieval chunks linked to larger parent chunks.
Code:
...
```

Use:

```text
Qwen3-Reranker-0.6B for hot path
Qwen3-Reranker-4B/8B for complex code queries
bge-reranker-v2-m3 for reliable baseline
```

### 9.8 Table Reranking

Do not rerank raw CSV only.

Use:

```text
query vs table title + columns + summary + important rows
```

Candidate:

```json
{
  "type": "table",
  "title": "Electrical characteristics",
  "columns": ["Parameter", "Condition", "Min", "Typ", "Max", "Unit"],
  "summary": "Voltage, current, and timing limits for the TPS5430 buck converter.",
  "important_rows": [
    "Input voltage range: 5.5V to 36V",
    "Switching frequency: 500 kHz typical"
  ],
  "raw_table_ref": "table_42"
}
```

After reranking, load the raw table for final answer generation.

---

## 10. Reranking Budgets and Throughput Policy

Cross-encoder reranking is expensive because it scores query-candidate pairs jointly.

Use budgets:

```text
Text reranker:
  top 50–200

Code reranker:
  top 30–100

Image/VL reranker:
  top 10–50

Video:
  text rerank top 50–200 clips
  visual rerank top 10–20 clips

Audio:
  transcript rerank top 50–200
```

Production policies:

```text
- Batch query-candidate pairs.
- Run text reranker separately from multimodal reranker.
- Cache rerank results for repeated queries.
- Cache normalized candidate representations.
- Limit visual reranking aggressively.
- Use 0.6B reranker for hot path when possible.
- Escalate only when score margins are low or query is complex.
```

---

## 11. Utility LLM Policy for RAG Pipelines

Use a lightweight instruct model for pipeline tasks.

Recommended default:

```text
Qwen3-1.7B-Instruct on vLLM
```

Use it for:

```text
- entity extraction
- relation extraction
- query expansion
- keyword generation
- document classification
- chunk labeling
- metadata extraction
- question decomposition
- file/symbol summaries
- table summaries
```

Fast path:

```text
Qwen3-0.6B-Instruct
```

Quality path:

```text
Qwen3-4B-Instruct
```

Recommended architecture:

```text
Fast utility model:
  Qwen3-0.6B-Instruct
  query expansion, tags, routing, simple metadata

Accurate utility model:
  Qwen3-1.7B-Instruct or Qwen3-4B-Instruct
  entity extraction, relation extraction, ontology mapping
```

---

## 12. Reasoning / Thinking Policy

Disable thinking/reasoning by default.

Reasoning usually hurts high-throughput extraction because it causes:

```text
- more generated tokens
- higher latency
- lower throughput
- more KV-cache pressure
- more risk of leaking reasoning into JSON
- little gain for simple structured tasks
```

No-thinking tasks:

```text
- entity extraction
- simple relation extraction
- query expansion
- classification
- metadata extraction
- chunk tagging
- routing
- keyword extraction
```

Thinking may help for:

```text
- complex relation extraction
- ontology mapping
- multi-hop query decomposition
- entity disambiguation
- graph construction from messy documents
- schema conflict resolution
```

Recommended policy:

```text
1. Run small non-thinking model first.
2. Validate output.
3. Escalate to larger or reasoning model only on malformed, low-confidence, or ambiguous cases.
```

---

## 13. Structured Output Policy

For extraction tasks, do **not** ask the model to “return JSON” without constraints.

Use:

```text
- temperature = 0
- JSON schema / guided decoding
- short max_tokens
- validation layer
- retry/repair path
```

Example extraction schema:

```json
{
  "entities": [
    {
      "text": "string",
      "type": "PERSON|ORG|PRODUCT|LOCATION|TECH|DATE|OTHER",
      "normalized": "string"
    }
  ],
  "relations": [
    {
      "subject": "string",
      "predicate": "string",
      "object": "string",
      "confidence": 0.0
    }
  ]
}
```

Production policy:

```text
Malformed JSON:
  retry once with repair prompt

Low confidence:
  escalate to larger model

Missing required fields:
  reject candidate or reprocess

Repeated failure:
  mark chunk as needs_review
```

---

## 14. Query Expansion Policy

Use query expansion selectively.

Good expansion targets:

```text
- aliases
- acronyms
- related technical terms
- synonyms
- multilingual variants
- error code variants
- code symbol variants
```

Example:

```text
User query:
  "CAN transceiver termination"

Expansion:
  - CAN bus termination resistor
  - 120 ohm resistor CANH CANL
  - differential bus termination
  - transceiver end-of-line resistor
```

Do not over-expand. Too many generated queries reduce precision.

Policy:

```text
Generate 3–8 expansions.
Use expansions in recall stage.
Rerank using original query + optional expanded intent.
```

---

## 15. Entity and Relation Extraction Policy

Use extraction primarily during ingestion, not query time.

Store:

```text
- entities
- normalized aliases
- relation triples
- source chunk IDs
- confidence
- provenance
```

Example:

```json
{
  "subject": "ADE9000",
  "predicate": "has_register",
  "object": "WFB_CFG",
  "confidence": 0.91,
  "source_chunk_id": "chunk_123",
  "page": 42
}
```

Use graph/entity indexes for:

```text
- exact entity lookup
- query expansion
- context expansion
- deduplication
- relationship-aware retrieval
```

---

## 16. Hybrid Retrieval Policy

Use multiple recall channels:

```text
1. vector search
2. BM25/full-text
3. metadata filters
4. symbol lookup for code
5. graph/entity lookup
6. image/video embedding search
```

Merge with reciprocal rank fusion or learned fusion.

Simple RRF formula:

```text
score(d) = Σ 1 / (k + rank_i(d))
```

Default `k`:

```text
k = 60
```

Then rerank fused candidates.

---

## 17. Context Expansion Policy

Never send only the retrieved child chunk if broader context matters.

Expansion rules:

```text
text child:
  include parent section

OCR block:
  include page text + page image reference

code symbol:
  include imports + surrounding class/file summary

table summary:
  include raw table

video clip:
  include neighboring transcript window and keyframes

audio segment:
  include neighboring speaker turns
```

Default expansion windows:

```text
Text:
  parent section or ±1 sibling chunk

Code:
  symbol + parent class + imports + file summary

Transcript:
  ±30–90 seconds

Video:
  clip + neighboring clip + keyframes

OCR:
  block + page-level context
```

---

## 18. Recommended End-to-End Pipeline

```text
Source files
  ↓
Type detection
  ↓
Parser/OCR/ASR/layout/code AST
  ↓
Structure-aware chunks
  ↓
Parent-child chunk generation
  ↓
Utility LLM metadata:
    - summaries
    - titles
    - entities
    - relations
    - query hints
  ↓
Embedding generation:
    - text embeddings
    - image embeddings
    - transcript embeddings
    - code embeddings
  ↓
Indexes:
    - vector
    - BM25
    - symbol
    - graph
    - metadata
  ↓
Query time:
    - query classification
    - optional query expansion
    - multi-index retrieval
    - fusion
    - modality-aware reranking
    - context expansion
    - answer generation
```

---

## 19. Deployment Defaults

### 19.1 vLLM Text Embedding Server

```bash
vllm serve Qwen/Qwen3-Embedding-4B \
  --task embed \
  --dtype auto \
  --max-model-len 8192
```

### 19.2 vLLM Text Reranker Server

Example pattern for Qwen3 reranker:

```bash
vllm serve Qwen/Qwen3-Reranker-0.6B \
  --task score \
  --dtype auto
```

Some Qwen3 reranker variants may require `hf_overrides` or sequence-classification conversion. Validate the exact model card/runtime docs before production.

### 19.3 vLLM Multimodal Embedding

```bash
vllm serve Qwen/Qwen3-VL-Embedding-8B \
  --trust-remote-code \
  --max-model-len 32768
```

### 19.4 vLLM Multimodal Reranker

```bash
vllm serve Qwen/Qwen3-VL-Reranker-8B \
  --runner pooling \
  --trust-remote-code
```

Validate exact `hf_overrides`, templates, and runtime requirements from the model card.

### 19.5 llama.cpp Embeddings

```bash
llama-server \
  -m embedding-model.gguf \
  --embeddings \
  --pooling mean
```

### 19.6 llama.cpp Reranker

```bash
llama-server \
  -m bge-reranker-v2-m3.gguf \
  --embedding \
  --pooling rank \
  --rerank
```

### 19.7 llama.cpp OCR

```bash
llama-server -hf ggml-org/GLM-OCR-GGUF:Q8_0
```

or:

```bash
llama-server -hf ggml-org/Qianfan-OCR-GGUF:Q8_0
```

---

## 20. Evaluation Policy

Evaluate each stage separately.

### 20.1 Embedding Evaluation

Measure:

```text
- recall@k
- MRR
- nDCG
- exact entity recall
- query latency
- throughput
- index size
```

Use test sets containing:

```text
- direct questions
- synonym questions
- acronym questions
- cross-modal questions
- code symbol questions
- table value questions
- OCR noisy questions
```

### 20.2 Reranker Evaluation

Measure:

```text
- nDCG@10
- MRR@10
- top-1 accuracy
- score calibration
- rerank latency
- batch throughput
- failure/malformed rate
```

### 20.3 End-to-End RAG Evaluation

Measure:

```text
- answer correctness
- citation correctness
- grounding rate
- hallucination rate
- context precision
- context recall
- cost/tokens per query
- p50/p95/p99 latency
```

---

## 21. Observability Policy

Log:

```text
- query
- query expansions
- retrieval candidates
- candidate source/channel
- fusion ranks
- reranker scores
- selected context
- generated answer
- citations/provenance
- latency per stage
- model versions
- parser/chunker versions
```

Store enough provenance to debug:

```text
"Why was this chunk retrieved?"
"Why did this candidate outrank that candidate?"
"Which model version embedded this chunk?"
"Which parser created this OCR text?"
```

---

## 22. Caching Policy

Cache:

```text
- embeddings by content hash + model version
- OCR outputs by file/page hash
- ASR transcripts by audio hash
- captions by image/frame hash
- utility LLM summaries by chunk hash
- rerank results by query hash + candidate IDs + reranker version
```

Invalidate when:

```text
- source content changes
- parser version changes
- chunker version changes
- embedding model changes
- reranker model changes
- prompt/schema version changes
```

---

## 23. Anti-Patterns

Avoid:

```text
- one universal chunk size for all documents
- vector search only
- multimodal rerank for every candidate
- raw CSV table embeddings only
- raw audio embeddings for speech RAG
- generic semantic chunking for code
- using LLM reasoning for every extraction task
- trusting community GGUF reranker conversions without validation
- embedding chunks without headings/source context
- sending only child chunks to final generation
- no validation for JSON extraction
- no provenance/citations
```

---

## 24. Best-Practice Defaults

A strong default stack:

```text
Runtime:
  vLLM for high-throughput embedding/rerank
  llama.cpp for GGUF OCR and low-resource embedding/rerank

Text embedding:
  Qwen3-Embedding-4B or BGE-M3

Fast embedding:
  Qwen3-Embedding-0.6B or EmbeddingGemma 300M GGUF

Text rerank:
  Qwen3-Reranker-0.6B or bge-reranker-v2-m3

Quality rerank:
  Qwen3-Reranker-4B/8B

Multimodal embedding:
  Qwen3-VL-Embedding

Multimodal rerank:
  Qwen3-VL-Reranker
  Nemotron Rerank-VL for lighter NVIDIA path

OCR:
  GLM-OCR / Qianfan-OCR / DeepSeek-OCR
  llama.cpp GGUF if local simplicity matters
  vLLM if throughput and official recipe support matter

Utility LLM:
  Qwen3-1.7B-Instruct
  Qwen3-0.6B-Instruct for hot path
  Qwen3-4B-Instruct for complex extraction
```

---

## 25. Modality Decision Matrix

| Data type | Chunking | Embedding | Reranking | Context expansion |
|---|---|---|---|---|
| Plain text | structure/semantic | text embedding | text reranker | parent section |
| PDFs | layout + headings | text + OCR + image optional | text, VL if visual | page/section |
| OCR scans | layout blocks | OCR text + visual | text first, VL top candidates | page image + text |
| Code | AST/symbol | symbol summary + code | text/code reranker | file/class/imports |
| Tables | table-aware | summary + columns + rows | text reranker | raw table |
| Images | image regions | visual + OCR + caption | VL reranker | image + OCR/caption |
| Video | scenes/clips | transcript + OCR + keyframes | text then VL | neighboring clips |
| Audio speech | ASR segments | transcript embedding | text reranker | speaker/time window |
| Audio non-speech | event windows | audio embeddings/classifier | text over descriptions | audio segment |

---

## 26. Final Recommendation

Use this production pattern:

```text
1. Structure-aware chunking first.
2. Parent-child chunks always.
3. Contextualized embedding text.
4. Multi-index retrieval.
5. Cheap text reranking on broad candidate sets.
6. Multimodal reranking only for top visual candidates.
7. Context expansion before answer generation.
8. Small non-thinking utility LLM for metadata/extraction.
9. Escalation path for ambiguous cases.
10. Strict versioning, validation, caching, and observability.
```

The most important combination is:

```text
parent-child chunks
+ contextual embeddings
+ hybrid retrieval
+ modality-aware reranking
+ context expansion
```

That combination will usually outperform simply using bigger embedding models or more complex semantic chunking.

---

## 27. Reference Links

### vLLM

- Supported models: https://docs.vllm.ai/en/stable/models/supported_models/
- Pooling/scoring/reranking docs: https://docs.vllm.ai/en/latest/models/pooling_models/scoring/
- Pooling specific models: https://docs.vllm.ai/en/latest/models/pooling_models/specific_models/
- DeepSeek-OCR recipe: https://docs.vllm.ai/projects/recipes/en/latest/DeepSeek/DeepSeek-OCR.html
- GLM-OCR recipe: https://docs.vllm.ai/projects/recipes/en/latest/GLM/GLM-OCR.html
- PaddleOCR-VL recipe: https://docs.vllm.ai/projects/recipes/en/latest/PaddlePaddle/PaddleOCR-VL.html
- HunyuanOCR recipe: https://docs.vllm.ai/projects/recipes/en/latest/Tencent-Hunyuan/HunyuanOCR.html

### llama.cpp / GGUF

- llama.cpp embeddings/rerank docs: https://ggml-org-llama-cpp.mintlify.app/inference/embeddings
- llama.cpp multimodal docs: https://ggml-org-llama-cpp.mintlify.app/inference/multimodal
- OCR models with llama.cpp: https://huggingface.co/blog/ggml-org/using-ocr-models-with-llama-cpp
- GLM-OCR-GGUF: https://huggingface.co/ggml-org/GLM-OCR-GGUF
- Qianfan-OCR-GGUF: https://huggingface.co/ggml-org/Qianfan-OCR-GGUF
- DeepSeek-OCR-GGUF: https://huggingface.co/ggml-org/DeepSeek-OCR-GGUF
- EmbeddingGemma GGUF: https://huggingface.co/ggml-org/embeddinggemma-300M-GGUF

### Model families

- Qwen3 Embedding: https://huggingface.co/Qwen/Qwen3-Embedding-8B
- Qwen3 VL Embedding: https://huggingface.co/Qwen/Qwen3-VL-Embedding-8B
- Qwen3 Reranker: https://huggingface.co/Qwen/Qwen3-Reranker-0.6B
- Qwen3 VL Reranker: https://huggingface.co/Qwen/Qwen3-VL-Reranker-8B
- NVIDIA Llama Nemotron Embed-VL: https://huggingface.co/nvidia/llama-nemotron-embed-vl-1b-v2
- NVIDIA Llama Nemotron Rerank-VL: https://huggingface.co/nvidia/llama-nemotron-rerank-vl-1b-v2
- Qianfan-OCR: https://huggingface.co/baidu/Qianfan-OCR
- GLM-OCR: https://huggingface.co/zai-org/GLM-OCR
- PaddleOCR-VL: https://huggingface.co/PaddlePaddle/PaddleOCR-VL
- HunyuanOCR: https://huggingface.co/tencent/HunyuanOCR
