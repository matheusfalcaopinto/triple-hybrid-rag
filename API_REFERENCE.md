# Triple-Hybrid-RAG API Reference

> **Version:** 2.0.0  
> **Last Updated:** January 2026

A comprehensive API reference for integrating the Triple-Hybrid-RAG system into your web project. This guide covers the REST API endpoints, data types, configuration options, and database schema.

---

## Table of Contents

1. [Overview](#overview)
2. [Quick Start](#quick-start)
3. [REST API Reference](#rest-api-reference)
   - [Health & Info](#health--info)
   - [Configuration](#configuration)
   - [Ingestion](#ingestion)
   - [Retrieval](#retrieval)
   - [Database Browsing](#database-browsing)
   - [Graph Visualization](#graph-visualization)
   - [Metrics](#metrics)
4. [Data Types & Structures](#data-types--structures)
5. [Configuration Reference](#configuration-reference)
6. [Database Schema](#database-schema)
7. [Error Handling](#error-handling)
8. [Examples](#examples)

---

## Overview

Triple-Hybrid-RAG is an advanced Retrieval-Augmented Generation system that combines three search channels:

- **Lexical Search** (BM25): Full-text search using PostgreSQL's `tsvector`
- **Semantic Search**: Vector similarity search using pgvector (HNSW indexes)
- **Graph Search**: Entity-based knowledge graph traversal

### Key Features

- Multimodal document ingestion (PDF, DOCX, XLSX, CSV, images)
- OCR processing via Local Visual RAG API
- Hierarchical parent/child chunking
- Jina AI or local embeddings support
- Multi-stage reranking pipeline
- Entity extraction and knowledge graph construction
- Real-time configuration management

### Base URL

```
http://localhost:8009/api
```

For HTTPS (with certificates):
```
https://localhost:8009/api
```

---

## Quick Start

### 1. Start the Backend

```bash
cd dashboard/backend
python main.py
```

### 2. Upload a Document

```bash
curl -X POST "http://localhost:8009/api/ingest/upload" \
  -F "file=@document.pdf"
```

### 3. Query the System

```bash
curl -X POST "http://localhost:8009/api/retrieve" \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the main topic?", "tenant_id": "default"}'
```

---

## REST API Reference

### Health & Info

#### `GET /api/health`

Health check endpoint for monitoring.

**Response:**
```json
{
  "status": "healthy",
  "timestamp": "2026-01-22T10:30:00.000000"
}
```

**Status Codes:**
| Code | Description |
|------|-------------|
| 200  | Service is healthy |

---

#### `GET /api/info`

Get API and system information.

**Response:**
```json
{
  "api_version": "2.0.0",
  "rag_enabled": true,
  "database_url": "localhost:54332/rag_db",
  "image_processing_mode": "auto",
  "supported_formats": [
    "pdf", "docx", "doc", "xlsx", "xls", "csv", 
    "txt", "md", "png", "jpg", "jpeg", "webp"
  ]
}
```

---

### Configuration

#### `GET /api/config`

Get current configuration with metadata for all parameters.

**Response:**
```json
{
  "config": {
    "rag_enabled": {
      "value": true,
      "category": "Feature Flags",
      "type": "boolean",
      "description": "Master enable/disable"
    },
    "rag_lexical_enabled": {
      "value": true,
      "category": "Feature Flags",
      "type": "boolean",
      "description": "Enable lexical (BM25) search"
    }
    // ... more config parameters
  },
  "categories": [
    "Chunking",
    "Database",
    "Diversity",
    "Embedding",
    "Feature Flags",
    "HyDE",
    "Jina AI",
    "Multi-Stage Reranking",
    "OCR",
    "Observability",
    "Query Expansion",
    "Retrieval Weights",
    "Top-K Settings"
  ]
}
```

---

#### `POST /api/config`

Update configuration values. Changes are persisted to `.env` file.

**Request Body:**
```json
{
  "updates": {
    "rag_lexical_enabled": true,
    "rag_semantic_top_k": 150,
    "rag_hyde_enabled": false
  }
}
```

**Response:**
```json
{
  "status": "updated",
  "updated_keys": ["rag_lexical_enabled", "rag_semantic_top_k", "rag_hyde_enabled"]
}
```

---

#### `POST /api/config/reload`

Reload configuration from `.env` file without updating values.

**Response:**
```json
{
  "status": "reloaded"
}
```

---

### Ingestion

#### `POST /api/ingest/upload`

Upload a file for multimodal ingestion. Processing happens asynchronously in the background.

**Request:**
- Content-Type: `multipart/form-data`
- Body: `file` - The file to upload

**Supported File Types:**
| Extension | Type |
|-----------|------|
| `.pdf` | PDF documents |
| `.docx`, `.doc` | Word documents |
| `.xlsx`, `.xls` | Excel spreadsheets |
| `.csv` | CSV files |
| `.txt`, `.md` | Plain text / Markdown |
| `.png`, `.jpg`, `.jpeg`, `.webp`, `.tiff`, `.bmp` | Images |

**Response:**
```json
{
  "job_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "pending",
  "file_type": "pdf",
  "file_name": "document.pdf"
}
```

**cURL Example:**
```bash
curl -X POST "http://localhost:8009/api/ingest/upload" \
  -F "file=@/path/to/document.pdf"
```

**JavaScript Example:**
```javascript
const formData = new FormData();
formData.append('file', fileInput.files[0]);

const response = await fetch('/api/ingest/upload', {
  method: 'POST',
  body: formData
});
const result = await response.json();
console.log('Job ID:', result.job_id);
```

---

#### `GET /api/ingest/status/{job_id}`

Get the status of an ingestion job with detailed stage information.

**Path Parameters:**
| Parameter | Type | Description |
|-----------|------|-------------|
| `job_id` | string (UUID) | The ingestion job ID |

**Response:**
```json
{
  "job_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "processing",
  "file_name": "abc123_document.pdf",
  "file_type": "pdf",
  "progress": 0.65,
  "stages": [
    {
      "name": "Loading",
      "status": "completed",
      "items_processed": 10,
      "error": null,
      "messages": ["Loading file: document.pdf", "Loaded 10 pages"],
      "details": {
        "file_type": "pdf",
        "pages": 10,
        "has_text": true,
        "has_images": true
      }
    },
    {
      "name": "OCR/Image",
      "status": "completed",
      "items_processed": 3,
      "error": null,
      "messages": ["Found 3 pages with images/scans"],
      "details": {
        "decision": "both_ocr_and_image",
        "ocr_pages": 3,
        "images_collected": 3
      }
    },
    {
      "name": "Chunking",
      "status": "completed",
      "items_processed": 45,
      "error": null,
      "messages": ["Creating text chunks (hierarchical)..."],
      "details": {
        "text_chunks": 40,
        "multimodal_chunks": 3,
        "image_only_chunks": 2
      }
    },
    {
      "name": "Embedding",
      "status": "running",
      "items_processed": 20,
      "error": null,
      "messages": ["Embedding 45 chunks..."],
      "details": {
        "provider": "jina"
      }
    },
    {
      "name": "Storage",
      "status": "pending",
      "items_processed": 0,
      "error": null,
      "messages": [],
      "details": {}
    },
    {
      "name": "Entity Extraction",
      "status": "pending",
      "items_processed": 0,
      "error": null,
      "messages": [],
      "details": {}
    }
  ],
  "result": null,
  "error": null,
  "created_at": "2026-01-22T10:30:00.000000",
  "updated_at": "2026-01-22T10:32:15.000000"
}
```

**Job Status Values:**
| Status | Description |
|--------|-------------|
| `pending` | Job created, waiting to start |
| `processing` | Job is currently being processed |
| `completed` | Job finished successfully |
| `failed` | Job encountered an error |

**Stage Status Values:**
| Status | Description |
|--------|-------------|
| `pending` | Stage not yet started |
| `running` | Stage currently executing |
| `completed` | Stage finished successfully |
| `failed` | Stage encountered an error |

**Completed Job Result:**
```json
{
  "result": {
    "document_id": "660e8400-e29b-41d4-a716-446655440001",
    "file_type": "pdf",
    "pages": 10,
    "pages_ocr": 3,
    "pages_images": 3,
    "parent_chunks": 12,
    "child_chunks": 45,
    "text_chunks": 40,
    "multimodal_chunks": 3,
    "image_only_chunks": 2,
    "entities": 28,
    "relations": 15
  }
}
```

---

#### `GET /api/ingest/jobs`

List all ingestion jobs.

**Response:**
```json
{
  "jobs": [
    {
      "job_id": "550e8400-e29b-41d4-a716-446655440000",
      "status": "completed",
      "file_name": "document.pdf",
      "file_type": "pdf",
      "progress": 1.0,
      "stages": [...],
      "result": {...},
      "error": null,
      "created_at": "2026-01-22T10:30:00.000000",
      "updated_at": "2026-01-22T10:35:00.000000"
    }
  ]
}
```

---

### Retrieval

#### `POST /api/retrieve`

Execute a triple-hybrid retrieval query combining lexical, semantic, and graph search.

**Request Body:**
```json
{
  "query": "What are the payment terms?",
  "tenant_id": "default",
  "collection": "contracts",
  "top_k": 10
}
```

**Request Parameters:**
| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `query` | string | Yes | - | The search query |
| `tenant_id` | string | No | `"default"` | Tenant identifier for multi-tenancy |
| `collection` | string | No | `null` | Filter by document collection |
| `top_k` | integer | No | Config value | Number of results to return |

**Response:**
```json
{
  "query": "What are the payment terms?",
  "results": [
    {
      "chunk_id": "770e8400-e29b-41d4-a716-446655440002",
      "document_id": "660e8400-e29b-41d4-a716-446655440001",
      "text": "Payment terms: Net 30 days from invoice date...",
      "parent_text": "Section 5: Payment Terms and Conditions...",
      "lexical_score": 0.85,
      "semantic_score": 0.92,
      "graph_score": 0.78,
      "rrf_score": 0.88,
      "rerank_score": 0.95,
      "final_score": 0.95,
      "metadata": {
        "page": 5,
        "section_heading": "Payment Terms"
      }
    }
  ],
  "total_results": 5,
  "channels": {
    "semantic": 100,
    "lexical": 50,
    "graph": 25
  }
}
```

**Score Fields:**
| Field | Description |
|-------|-------------|
| `lexical_score` | BM25 full-text search score |
| `semantic_score` | Vector cosine similarity (0-1) |
| `graph_score` | Entity/relation graph relevance score |
| `rrf_score` | Reciprocal Rank Fusion combined score |
| `rerank_score` | Cross-encoder reranking score |
| `final_score` | Final score after all processing |

**JavaScript Example:**
```javascript
const response = await fetch('/api/retrieve', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({
    query: 'What are the payment terms?',
    tenant_id: 'default',
    top_k: 5
  })
});

const data = await response.json();
data.results.forEach(result => {
  console.log(`Score: ${result.final_score}, Text: ${result.text}`);
});
```

---

### Database Browsing

#### `GET /api/database/stats`

Get database statistics showing total counts.

**Response:**
```json
{
  "documents": 25,
  "parent_chunks": 150,
  "child_chunks": 750,
  "entities": 320,
  "relations": 180
}
```

---

#### `GET /api/database/documents`

List all documents with pagination.

**Query Parameters:**
| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `limit` | integer | 50 | Maximum documents to return |
| `offset` | integer | 0 | Number of documents to skip |

**Response:**
```json
{
  "documents": [
    {
      "id": "660e8400-e29b-41d4-a716-446655440001",
      "tenant_id": "default",
      "file_name": "abc123_document.pdf",
      "collection": "general",
      "title": "document",
      "status": "completed",
      "chunk_count": 45,
      "created_at": "2026-01-22T10:30:00.000000",
      "has_file": true,
      "download_url": "/api/documents/660e8400-e29b-41d4-a716-446655440001/download"
    }
  ]
}
```

---

#### `GET /api/database/documents/{document_id}/details`

Get complete document details including chunks, entities, and relations.

**Path Parameters:**
| Parameter | Type | Description |
|-----------|------|-------------|
| `document_id` | string (UUID) | The document ID |

**Response:**
```json
{
  "document": {
    "id": "660e8400-e29b-41d4-a716-446655440001",
    "tenant_id": "default",
    "file_name": "document.pdf",
    "collection": "general",
    "title": "document",
    "status": "completed",
    "created_at": "2026-01-22T10:30:00.000000"
  },
  "parent_chunks": [
    {
      "id": "770e8400-e29b-41d4-a716-446655440003",
      "index": 0,
      "text": "Section 1: Introduction...",
      "token_count": 850,
      "page_start": 1,
      "section_heading": "Introduction"
    }
  ],
  "child_chunks": [
    {
      "id": "770e8400-e29b-41d4-a716-446655440002",
      "parent_id": "770e8400-e29b-41d4-a716-446655440003",
      "index": 0,
      "text": "This document describes...",
      "token_count": 180,
      "page": 1,
      "modality": "text",
      "has_image": false
    }
  ],
  "entities": [
    {
      "id": "880e8400-e29b-41d4-a716-446655440004",
      "name": "Acme Corporation",
      "entity_type": "ORGANIZATION",
      "mentions": [
        {
          "chunk_id": "770e8400-e29b-41d4-a716-446655440002",
          "start_char": 25,
          "end_char": 41,
          "confidence": 0.95
        }
      ]
    }
  ],
  "relations": [
    {
      "id": "990e8400-e29b-41d4-a716-446655440005",
      "source": {
        "id": "880e8400-e29b-41d4-a716-446655440004",
        "name": "Acme Corporation",
        "type": "ORGANIZATION"
      },
      "target": {
        "id": "880e8400-e29b-41d4-a716-446655440006",
        "name": "John Smith",
        "type": "PERSON"
      },
      "relation_type": "WORKS_FOR",
      "confidence": 0.88
    }
  ],
  "stats": {
    "parent_chunks": 12,
    "child_chunks": 45,
    "entities": 28,
    "relations": 15
  }
}
```

---

#### `DELETE /api/database/documents/{document_id}`

Delete a document and all related data (cascade delete).

**Path Parameters:**
| Parameter | Type | Description |
|-----------|------|-------------|
| `document_id` | string (UUID) | The document ID to delete |

**Response:**
```json
{
  "status": "deleted",
  "document_id": "660e8400-e29b-41d4-a716-446655440001",
  "deleted": {
    "parent_chunks": 12,
    "child_chunks": 45,
    "orphaned_entities": 5,
    "file_deleted": true
  }
}
```

---

#### `DELETE /api/database/documents/batch`

Delete multiple documents by ID.

**Request Body:**
```json
["660e8400-e29b-41d4-a716-446655440001", "660e8400-e29b-41d4-a716-446655440002"]
```

**Response:**
```json
{
  "results": [
    {"id": "660e8400-e29b-41d4-a716-446655440001", "status": "deleted"},
    {"id": "660e8400-e29b-41d4-a716-446655440002", "status": "error", "error": "Document not found"}
  ]
}
```

---

#### `GET /api/documents/{document_id}/download`

Download the original uploaded document file.

**Path Parameters:**
| Parameter | Type | Description |
|-----------|------|-------------|
| `document_id` | string (UUID) | The document ID |

**Response:**
- Content-Type: `application/octet-stream`
- Body: Raw file bytes

---

#### `GET /api/chunks/{chunk_id}/image`

Get the image data for a multimodal chunk.

**Path Parameters:**
| Parameter | Type | Description |
|-----------|------|-------------|
| `chunk_id` | string (UUID) | The chunk ID |

**Response:**
- Content-Type: `image/png`
- Body: Raw image bytes
- Cache-Control: `max-age=3600`

---

#### `GET /api/database/entities`

List entities with optional filtering.

**Query Parameters:**
| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `limit` | integer | 50 | Maximum entities to return |
| `offset` | integer | 0 | Number of entities to skip |
| `entity_type` | string | null | Filter by entity type |

**Response:**
```json
{
  "entities": [
    {
      "id": "880e8400-e29b-41d4-a716-446655440004",
      "name": "Acme Corporation",
      "entity_type": "ORGANIZATION",
      "mention_count": 15
    }
  ]
}
```

---

### Graph Visualization

#### `GET /api/graph/data`

Get all entities and relations for graph visualization (force-directed graphs).

**Query Parameters:**
| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `limit` | integer | 500 | Maximum nodes to return |

**Response:**
```json
{
  "nodes": [
    {
      "id": "880e8400-e29b-41d4-a716-446655440004",
      "name": "Acme Corporation",
      "type": "ORGANIZATION",
      "mentions": 15
    },
    {
      "id": "880e8400-e29b-41d4-a716-446655440006",
      "name": "John Smith",
      "type": "PERSON",
      "mentions": 8
    }
  ],
  "edges": [
    {
      "id": "990e8400-e29b-41d4-a716-446655440005",
      "source": "880e8400-e29b-41d4-a716-446655440006",
      "target": "880e8400-e29b-41d4-a716-446655440004",
      "type": "WORKS_FOR",
      "confidence": 0.88
    }
  ],
  "stats": {
    "total_nodes": 320,
    "total_edges": 180,
    "entity_types": ["ORGANIZATION", "PERSON", "PRODUCT", "LOCATION"]
  }
}
```

---

#### `GET /api/graph/entity/{entity_id}`

Get detailed information about a specific entity including all its relations.

**Path Parameters:**
| Parameter | Type | Description |
|-----------|------|-------------|
| `entity_id` | string (UUID) | The entity ID |

**Response:**
```json
{
  "entity": {
    "id": "880e8400-e29b-41d4-a716-446655440004",
    "name": "Acme Corporation",
    "type": "ORGANIZATION",
    "tenant_id": "default"
  },
  "mentions": [
    {
      "chunk_id": "770e8400-e29b-41d4-a716-446655440002",
      "char_start": 25,
      "char_end": 41,
      "confidence": 0.95,
      "text_snippet": "The agreement between Acme Corporation and...",
      "document": "contract.pdf"
    }
  ],
  "relations": {
    "outgoing": [
      {
        "id": "990e8400-e29b-41d4-a716-446655440007",
        "type": "LOCATED_IN",
        "confidence": 0.92,
        "target": {
          "id": "880e8400-e29b-41d4-a716-446655440008",
          "name": "New York",
          "type": "LOCATION"
        }
      }
    ],
    "incoming": [
      {
        "id": "990e8400-e29b-41d4-a716-446655440005",
        "type": "WORKS_FOR",
        "confidence": 0.88,
        "source": {
          "id": "880e8400-e29b-41d4-a716-446655440006",
          "name": "John Smith",
          "type": "PERSON"
        }
      }
    ]
  },
  "stats": {
    "mention_count": 15,
    "outgoing_relations": 3,
    "incoming_relations": 8
  }
}
```

---

### Metrics

#### `GET /api/metrics`

Get pipeline metrics and system status.

**Response:**
```json
{
  "database": {
    "documents": 25,
    "parent_chunks": 150,
    "child_chunks": 750,
    "entities": 320,
    "relations": 180
  },
  "config": {
    "rag_enabled": true,
    "lexical_enabled": true,
    "semantic_enabled": true,
    "graph_enabled": true,
    "rerank_enabled": true,
    "hyde_enabled": true,
    "query_expansion_enabled": true,
    "diversity_enabled": true,
    "ocr_enabled": true
  },
  "ingestion_jobs": {
    "total": 50,
    "pending": 0,
    "processing": 2,
    "completed": 45,
    "failed": 3
  }
}
```

---

## Data Types & Structures

### Enums

#### FileType
```typescript
enum FileType {
  PDF = "pdf",
  DOCX = "docx",
  TXT = "txt",
  CSV = "csv",
  XLSX = "xlsx",
  JSON = "json",
  JSONL = "jsonl",
  LOG = "log",
  IMAGE = "image",
  UNKNOWN = "unknown"
}
```

#### Modality
```typescript
enum Modality {
  TEXT = "text",
  IMAGE = "image",
  TABLE = "table",
  MIXED = "mixed"
}
```

#### EntityType
```typescript
enum EntityType {
  PERSON = "PERSON",
  ORGANIZATION = "ORGANIZATION",
  PRODUCT = "PRODUCT",
  CLAUSE = "CLAUSE",
  DATE = "DATE",
  MONEY = "MONEY",
  PERCENTAGE = "PERCENTAGE",
  LOCATION = "LOCATION",
  TECHNICAL_TERM = "TECHNICAL_TERM",
  REGULATION = "REGULATION",
  EVENT = "EVENT",
  CONCEPT = "CONCEPT",
  PROCESS = "PROCESS",
  SERVICE = "SERVICE",
  RESOURCE = "RESOURCE",
  CATEGORY = "CATEGORY",
  METRIC = "METRIC"
}
```

#### RelationType
```typescript
enum RelationType {
  WORKS_FOR = "WORKS_FOR",
  LOCATED_IN = "LOCATED_IN",
  PART_OF = "PART_OF",
  RELATED_TO = "RELATED_TO",
  MENTIONS = "MENTIONS",
  DEFINES = "DEFINES",
  REFERENCES = "REFERENCES",
  DEPENDS_ON = "DEPENDS_ON",
  CREATED_BY = "CREATED_BY",
  OWNED_BY = "OWNED_BY"
}
```

#### IngestionStatus
```typescript
enum IngestionStatus {
  PENDING = "pending",
  PROCESSING = "processing",
  COMPLETED = "completed",
  FAILED = "failed"
}
```

#### SearchChannel
```typescript
enum SearchChannel {
  LEXICAL = "lexical",
  SEMANTIC = "semantic",
  GRAPH = "graph"
}
```

### Request Models

#### ConfigUpdate
```typescript
interface ConfigUpdate {
  updates: Record<string, any>;
}
```

#### QueryRequest
```typescript
interface QueryRequest {
  query: string;
  tenant_id?: string;  // default: "default"
  collection?: string;
  top_k?: number;
}
```

### Response Models

#### IngestionJob
```typescript
interface IngestionJob {
  job_id: string;
  status: "pending" | "processing" | "completed" | "failed";
  file_name: string;
  file_type: string;
  progress: number;  // 0.0 to 1.0
  stages: IngestionStage[];
  result?: IngestionResult;
  error?: string;
  created_at: string;  // ISO 8601
  updated_at: string;  // ISO 8601
}
```

#### IngestionStage
```typescript
interface IngestionStage {
  name: string;
  status: "pending" | "running" | "completed" | "failed";
  items_processed: number;
  error?: string;
  messages: string[];
  details: Record<string, any>;
}
```

#### SearchResult
```typescript
interface SearchResult {
  chunk_id: string;
  document_id: string;
  text: string;
  parent_text?: string;
  page?: number;
  modality: Modality;
  lexical_score: number;
  semantic_score: number;
  graph_score: number;
  rrf_score: number;
  rerank_score?: number;
  final_score: number;
  metadata: Record<string, any>;
}
```

#### GraphNode
```typescript
interface GraphNode {
  id: string;
  name: string;
  type: string;  // EntityType
  mentions: number;
}
```

#### GraphEdge
```typescript
interface GraphEdge {
  id: string;
  source: string;  // Entity ID
  target: string;  // Entity ID
  type: string;    // RelationType
  confidence?: number;
}
```

---

## Configuration Reference

All configuration options can be set via environment variables or the `/api/config` endpoint.

### Database

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `DATABASE_URL` | string | `postgresql://postgres:postgres@localhost:54332/rag_db` | PostgreSQL connection URL |
| `DATABASE_POOL_SIZE` | integer | 10 | Connection pool size |
| `DATABASE_MAX_OVERFLOW` | integer | 20 | Max overflow connections |

### API Keys

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `OPENAI_API_KEY` | string | - | OpenAI API key |
| `OPENAI_BASE_URL` | string | `https://api.openai.com/v1` | OpenAI API base URL |
| `OPENAI_MODEL` | string | `gpt-4` | Default OpenAI model |
| `JINA_API_KEY` | string | - | Jina AI API key |
| `JINA_API_BASE` | string | `https://api.jina.ai/v1` | Jina API base URL |

### Jina AI Settings

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `JINA_EMBED_MODEL` | string | `jina-embeddings-v4` | Jina embedding model |
| `JINA_EMBED_DIMENSIONS` | integer | 1024 | Output embedding dimensions |
| `JINA_EMBED_BATCH_SIZE` | integer | 100 | Batch size for embeddings |
| `JINA_EMBED_TIMEOUT` | float | 60.0 | Request timeout (seconds) |
| `JINA_EMBED_RPM_LIMIT` | integer | 100 | Requests per minute limit |
| `JINA_EMBED_TPM_LIMIT` | integer | 100000 | Tokens per minute limit |
| `JINA_RERANK_MODEL` | string | `jina-reranker-v3` | Jina reranker model |
| `JINA_RERANK_TOP_N` | integer | 20 | Top N results from reranker |
| `JINA_RERANK_TIMEOUT` | float | 30.0 | Reranker request timeout |

### Provider Selection

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `RAG_EMBED_PROVIDER` | string | `jina` | Embedding provider: `jina`, `local`, or `local_vrag` |
| `RAG_RERANK_PROVIDER` | string | `jina` | Reranker provider: `jina`, `local`, or `local_vrag` |
| `RAG_IMAGE_PROCESSING_MODE` | string | `auto` | Image processing: `text`, `image`, `both`, or `auto` |

### Local Visual RAG API

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `LOCAL_VRAG_API_BASE` | string | `https://localhost:9443` | Local Visual RAG API URL |
| `LOCAL_VRAG_BATCH_SIZE` | integer | 32 | Batch size |
| `LOCAL_VRAG_TIMEOUT` | float | 120.0 | Request timeout (seconds) |
| `LOCAL_VRAG_MAX_CONCURRENT` | integer | 4 | Max concurrent requests |

### Feature Flags

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `RAG_ENABLED` | boolean | true | Master enable/disable |
| `RAG_LEXICAL_ENABLED` | boolean | true | Enable lexical (BM25) search |
| `RAG_SEMANTIC_ENABLED` | boolean | true | Enable semantic (vector) search |
| `RAG_GRAPH_ENABLED` | boolean | true | Enable graph search |
| `RAG_RERANK_ENABLED` | boolean | true | Enable reranking |
| `RAG_DENOISE_ENABLED` | boolean | true | Enable conformal denoising |
| `RAG_QUERY_PLANNER_ENABLED` | boolean | true | Enable query planner |
| `RAG_ENTITY_EXTRACTION_ENABLED` | boolean | true | Enable entity extraction |
| `RAG_OCR_ENABLED` | boolean | true | Enable OCR for images |
| `RAG_MULTIMODAL_EMBEDDING_ENABLED` | boolean | true | Enable multimodal embeddings |

### Chunking Configuration

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `RAG_PARENT_CHILD_CHUNKING` | boolean | true | Enable hierarchical chunking |
| `RAG_MATRYOSHKA_EMBEDDINGS` | boolean | true | Enable Matryoshka truncation |
| `RAG_PARENT_CHUNK_TOKENS` | integer | 800 | Target parent chunk size |
| `RAG_PARENT_CHUNK_MAX_TOKENS` | integer | 1000 | Maximum parent chunk size |
| `RAG_CHILD_CHUNK_TOKENS` | integer | 200 | Target child chunk size |
| `RAG_CHUNK_OVERLAP_TOKENS` | integer | 50 | Overlap between chunks |

### Retrieval Weights

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `RAG_LEXICAL_WEIGHT` | float | 0.7 | Lexical channel RRF weight |
| `RAG_SEMANTIC_WEIGHT` | float | 0.8 | Semantic channel RRF weight |
| `RAG_GRAPH_WEIGHT` | float | 1.0 | Graph channel RRF weight |

### Top-K Settings

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `RAG_LEXICAL_TOP_K` | integer | 50 | Max results from FTS |
| `RAG_SEMANTIC_TOP_K` | integer | 100 | Max results from vector search |
| `RAG_GRAPH_TOP_K` | integer | 50 | Max results from graph search |
| `RAG_RERANK_TOP_K` | integer | 20 | Results to rerank |
| `RAG_FINAL_TOP_K` | integer | 5 | Final results after rerank |

### Safety & Denoising

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `RAG_SAFETY_THRESHOLD` | float | 0.6 | Minimum similarity threshold |
| `RAG_DENOISE_ALPHA` | float | 0.6 | Conformal denoising alpha |

### HyDE (Hypothetical Document Embeddings)

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `RAG_HYDE_ENABLED` | boolean | true | Enable HyDE |
| `RAG_HYDE_MODEL` | string | `gpt-4o-mini` | LLM model for HyDE |
| `RAG_HYDE_TEMPERATURE` | float | 0.7 | Temperature for generation |
| `RAG_HYDE_NUM_HYPOTHETICALS` | integer | 1 | Number of hypothetical docs |
| `RAG_HYDE_CACHE_ENABLED` | boolean | true | Enable HyDE caching |

### Query Expansion

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `RAG_QUERY_EXPANSION_ENABLED` | boolean | true | Enable query expansion |
| `RAG_QUERY_EXPANSION_NUM_VARIANTS` | integer | 3 | Number of query variants |
| `RAG_QUERY_EXPANSION_MODEL` | string | `gpt-4o-mini` | LLM model |
| `RAG_QUERY_PRF_ENABLED` | boolean | true | Enable Pseudo-Relevance Feedback |
| `RAG_QUERY_PRF_TOP_K` | integer | 3 | Top-k docs for PRF |
| `RAG_QUERY_DECOMPOSITION_ENABLED` | boolean | true | Enable query decomposition |

### Multi-Stage Reranking

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `RAG_MULTISTAGE_RERANK_ENABLED` | boolean | true | Enable multi-stage reranking |
| `RAG_RERANK_STAGE1_ENABLED` | boolean | true | Enable Stage 1 (bi-encoder) |
| `RAG_RERANK_STAGE1_TOP_K` | integer | 100 | Top-k after Stage 1 |
| `RAG_RERANK_STAGE2_ENABLED` | boolean | true | Enable Stage 2 (cross-encoder) |
| `RAG_RERANK_STAGE2_TOP_K` | integer | 30 | Top-k after Stage 2 |
| `RAG_RERANK_STAGE2_MODEL` | string | `gpt-4o-mini` | Cross-encoder model |
| `RAG_RERANK_STAGE3_ENABLED` | boolean | true | Enable Stage 3 (MMR diversity) |
| `RAG_RERANK_MMR_LAMBDA` | float | 0.7 | MMR lambda (0=diversity, 1=relevance) |
| `RAG_RERANK_STAGE4_ENABLED` | boolean | true | Enable Stage 4 (calibration) |

### Diversity Optimization

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `RAG_DIVERSITY_ENABLED` | boolean | true | Enable diversity optimization |
| `RAG_DIVERSITY_MMR_LAMBDA` | float | 0.7 | MMR lambda |
| `RAG_DIVERSITY_MAX_PER_DOCUMENT` | integer | 3 | Max results per document |
| `RAG_DIVERSITY_MAX_PER_PAGE` | integer | 2 | Max results per page |

### Gundam Tiling OCR

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `RAG_GUNDAM_TILING_ENABLED` | boolean | true | Enable tiling for large images |
| `RAG_GUNDAM_MIN_IMAGE_SIZE` | integer | 1500 | Min size to trigger tiling (px) |
| `RAG_GUNDAM_TILE_SIZE` | integer | 1024 | Tile size in pixels |
| `RAG_GUNDAM_OVERLAP` | integer | 128 | Overlap between tiles |
| `RAG_GUNDAM_MAX_TILES` | integer | 16 | Max tiles per image |
| `RAG_GUNDAM_MERGE_STRATEGY` | string | `fuzzy` | Merge strategy: `fuzzy`, `concat`, `vote` |

### Entity Extraction

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `RAG_NER_MODEL` | string | `gpt-4` | NER model |
| `RAG_NER_TEMPERATURE` | float | 0.0 | NER temperature |
| `RAG_NER_MAX_CHUNKS_PER_REQUEST` | integer | 8 | Max chunks per NER request |
| `RAG_ENTITY_TYPES` | string | `PERSON,ORGANIZATION,...` | Comma-separated entity types |

### Observability

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `RAG_METRICS_ENABLED` | boolean | false | Enable Prometheus metrics |
| `RAG_METRICS_PORT` | integer | 9190 | Metrics endpoint port |
| `LOG_LEVEL` | string | `INFO` | Log level |
| `LOG_FORMAT` | string | `json` | Log format: `json` or `text` |

---

## Database Schema

### Tables

#### `rag_documents`

Stores document metadata.

| Column | Type | Description |
|--------|------|-------------|
| `id` | UUID | Primary key |
| `tenant_id` | TEXT | Multi-tenancy identifier |
| `hash_sha256` | TEXT | File content hash for deduplication |
| `file_name` | TEXT | Original file name |
| `file_path` | TEXT | File path on disk |
| `mime_type` | TEXT | MIME type |
| `collection` | TEXT | Document collection (default: 'general') |
| `title` | TEXT | Document title |
| `tags` | TEXT[] | Document tags |
| `ingestion_status` | TEXT | Status: pending, processing, completed, failed |
| `error_message` | TEXT | Error message if failed |
| `metadata` | JSONB | Additional metadata |
| `created_at` | TIMESTAMPTZ | Creation timestamp |
| `updated_at` | TIMESTAMPTZ | Last update timestamp |

---

#### `rag_parent_chunks`

Stores parent (context) chunks (~800-1000 tokens).

| Column | Type | Description |
|--------|------|-------------|
| `id` | UUID | Primary key |
| `document_id` | UUID | Foreign key to rag_documents |
| `tenant_id` | TEXT | Multi-tenancy identifier |
| `index_in_document` | INT | Position in document |
| `text` | TEXT | Chunk text content |
| `token_count` | INT | Token count |
| `page_start` | INT | Starting page number |
| `page_end` | INT | Ending page number |
| `section_heading` | TEXT | Section heading if detected |
| `ocr_confidence` | REAL | OCR confidence score |
| `metadata` | JSONB | Additional metadata |
| `created_at` | TIMESTAMPTZ | Creation timestamp |

---

#### `rag_child_chunks`

Stores child (retrieval) chunks (~200 tokens) with embeddings.

| Column | Type | Description |
|--------|------|-------------|
| `id` | UUID | Primary key |
| `parent_id` | UUID | Foreign key to rag_parent_chunks |
| `document_id` | UUID | Foreign key to rag_documents |
| `tenant_id` | TEXT | Multi-tenancy identifier |
| `index_in_parent` | INT | Position in parent chunk |
| `text` | TEXT | Chunk text content |
| `token_count` | INT | Token count |
| `start_char_offset` | INT | Start character offset |
| `end_char_offset` | INT | End character offset |
| `page` | INT | Page number |
| `modality` | TEXT | Content type: text, image, table, mixed |
| `content_hash` | TEXT | Content hash for deduplication |
| `embedding_1024` | VECTOR(1024) | Text embedding |
| `image_embedding_1024` | VECTOR(1024) | Image embedding (multimodal) |
| `image_data` | BYTEA | Raw image data |
| `metadata` | JSONB | Additional metadata |
| `created_at` | TIMESTAMPTZ | Creation timestamp |

---

#### `rag_entities`

Stores knowledge graph entities (nodes).

| Column | Type | Description |
|--------|------|-------------|
| `id` | UUID | Primary key |
| `tenant_id` | TEXT | Multi-tenancy identifier |
| `document_id` | UUID | Foreign key to rag_documents |
| `entity_type` | TEXT | Entity type (PERSON, ORGANIZATION, etc.) |
| `name` | TEXT | Entity name |
| `canonical_name` | TEXT | Normalized name for deduplication |
| `description` | TEXT | Entity description |
| `metadata` | JSONB | Additional metadata |
| `created_at` | TIMESTAMPTZ | Creation timestamp |

---

#### `rag_relations`

Stores knowledge graph relations (edges).

| Column | Type | Description |
|--------|------|-------------|
| `id` | UUID | Primary key |
| `tenant_id` | TEXT | Multi-tenancy identifier |
| `document_id` | UUID | Foreign key to rag_documents |
| `relation_type` | TEXT | Relation type (WORKS_FOR, LOCATED_IN, etc.) |
| `subject_entity_id` | UUID | Source entity ID |
| `object_entity_id` | UUID | Target entity ID |
| `confidence` | REAL | Confidence score (0-1) |
| `source_parent_id` | UUID | Parent chunk where relation was found |
| `metadata` | JSONB | Additional metadata |
| `created_at` | TIMESTAMPTZ | Creation timestamp |

---

#### `rag_entity_mentions`

Links entities to their mentions in chunks.

| Column | Type | Description |
|--------|------|-------------|
| `id` | UUID | Primary key |
| `entity_id` | UUID | Foreign key to rag_entities |
| `parent_chunk_id` | UUID | Foreign key to rag_parent_chunks |
| `child_chunk_id` | UUID | Foreign key to rag_child_chunks |
| `document_id` | UUID | Foreign key to rag_documents |
| `mention_text` | TEXT | The actual mention text |
| `confidence` | REAL | Confidence score (0-1) |
| `char_start` | INT | Start character position |
| `char_end` | INT | End character position |
| `created_at` | TIMESTAMPTZ | Creation timestamp |

---

### Database Functions

#### `rag_lexical_search`

BM25-style full-text search.

```sql
SELECT * FROM rag_lexical_search(
  p_tenant_id TEXT,
  p_query TEXT,
  p_limit INT DEFAULT 50,
  p_collection TEXT DEFAULT NULL
);
```

**Returns:** `child_id`, `parent_id`, `document_id`, `text`, `page`, `modality`, `rank`

---

#### `rag_semantic_search`

Vector similarity search using HNSW index.

```sql
SELECT * FROM rag_semantic_search(
  p_tenant_id TEXT,
  p_embedding VECTOR(1024),
  p_limit INT DEFAULT 100,
  p_collection TEXT DEFAULT NULL
);
```

**Returns:** `child_id`, `parent_id`, `document_id`, `text`, `page`, `modality`, `similarity`

---

#### `rag_image_semantic_search`

Image vector similarity search for multimodal content.

```sql
SELECT * FROM rag_image_semantic_search(
  p_tenant_id TEXT,
  p_embedding VECTOR(1024),
  p_limit INT DEFAULT 50,
  p_collection TEXT DEFAULT NULL
);
```

**Returns:** `child_id`, `parent_id`, `document_id`, `text`, `page`, `modality`, `similarity`

---

#### `rag_get_parent_with_children`

Get a parent chunk with all its children.

```sql
SELECT * FROM rag_get_parent_with_children(p_parent_id UUID);
```

**Returns:** `parent_id`, `parent_text`, `parent_page_start`, `parent_page_end`, `parent_section`, `child_id`, `child_text`, `child_page`, `child_modality`

---

## Error Handling

### HTTP Status Codes

| Code | Description |
|------|-------------|
| 200 | Success |
| 400 | Bad Request (invalid parameters) |
| 404 | Not Found (resource doesn't exist) |
| 500 | Internal Server Error |

### Error Response Format

```json
{
  "detail": "Error message describing what went wrong"
}
```

### Common Errors

| Error | Cause | Solution |
|-------|-------|----------|
| "Unsupported file type" | File extension not supported | Use supported formats |
| "Job not found" | Invalid job_id | Check the job ID |
| "Document not found" | Document deleted or never existed | Verify document ID |
| "Invalid document ID format" | Malformed UUID | Use valid UUID format |
| "No text content extracted" | Empty document or OCR failed | Enable OCR or check file |

---

## Examples

### Complete Ingestion Workflow

```javascript
// 1. Upload document
const formData = new FormData();
formData.append('file', file);

const uploadResponse = await fetch('/api/ingest/upload', {
  method: 'POST',
  body: formData
});
const { job_id } = await uploadResponse.json();

// 2. Poll for completion
let status = 'processing';
while (status === 'processing' || status === 'pending') {
  await new Promise(resolve => setTimeout(resolve, 1000));
  
  const statusResponse = await fetch(`/api/ingest/status/${job_id}`);
  const job = await statusResponse.json();
  status = job.status;
  
  console.log(`Progress: ${Math.round(job.progress * 100)}%`);
  
  if (status === 'completed') {
    console.log('Ingestion complete:', job.result);
  } else if (status === 'failed') {
    console.error('Ingestion failed:', job.error);
  }
}
```

### Search with Context Expansion

```javascript
// Query with parent context
const response = await fetch('/api/retrieve', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({
    query: 'What are the warranty terms?',
    tenant_id: 'default',
    top_k: 5
  })
});

const data = await response.json();

// Display results with context
data.results.forEach((result, index) => {
  console.log(`\n--- Result ${index + 1} (Score: ${result.final_score.toFixed(3)}) ---`);
  console.log('Matched Text:', result.text);
  
  if (result.parent_text) {
    console.log('\nFull Context:', result.parent_text);
  }
});
```

### Graph Visualization with D3.js

```javascript
// Fetch graph data
const response = await fetch('/api/graph/data?limit=200');
const { nodes, edges } = await response.json();

// Convert to D3 format
const d3Nodes = nodes.map(n => ({
  id: n.id,
  name: n.name,
  group: n.type,
  size: Math.max(5, Math.log(n.mentions + 1) * 5)
}));

const d3Links = edges.map(e => ({
  source: e.source,
  target: e.target,
  type: e.type
}));

// Use with D3 force simulation
const simulation = d3.forceSimulation(d3Nodes)
  .force('link', d3.forceLink(d3Links).id(d => d.id))
  .force('charge', d3.forceManyBody())
  .force('center', d3.forceCenter(width / 2, height / 2));
```

### Configuration Management

```javascript
// Get current config
const configResponse = await fetch('/api/config');
const { config, categories } = await configResponse.json();

// Update specific settings
await fetch('/api/config', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({
    updates: {
      rag_semantic_top_k: 150,
      rag_hyde_enabled: true,
      rag_diversity_enabled: true
    }
  })
});

// Reload config from file
await fetch('/api/config/reload', { method: 'POST' });
```

### Batch Document Deletion

```javascript
// Delete multiple documents
const documentIds = [
  '660e8400-e29b-41d4-a716-446655440001',
  '660e8400-e29b-41d4-a716-446655440002'
];

const response = await fetch('/api/database/documents/batch', {
  method: 'DELETE',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(documentIds)
});

const { results } = await response.json();
results.forEach(r => {
  if (r.status === 'deleted') {
    console.log(`Deleted: ${r.id}`);
  } else {
    console.error(`Failed to delete ${r.id}: ${r.error}`);
  }
});
```

---

## TypeScript Definitions

For TypeScript projects, here are complete type definitions:

```typescript
// types/api.ts

export interface ConfigValue {
  value: any;
  category: string;
  type: 'boolean' | 'string' | 'integer' | 'float';
  description: string;
  min?: number;
  max?: number;
}

export interface ConfigResponse {
  config: Record<string, ConfigValue>;
  categories: string[];
}

export interface QueryRequest {
  query: string;
  tenant_id?: string;
  collection?: string;
  top_k?: number;
}

export interface SearchResult {
  chunk_id: string;
  document_id: string;
  text: string;
  parent_text?: string;
  page?: number;
  lexical_score: number;
  semantic_score: number;
  graph_score: number;
  rrf_score: number;
  rerank_score?: number;
  final_score: number;
  metadata: Record<string, any>;
}

export interface RetrievalResponse {
  query: string;
  results: SearchResult[];
  total_results: number;
  channels: {
    semantic: number;
    lexical: number;
    graph: number;
  };
}

export interface IngestionStage {
  name: string;
  status: 'pending' | 'running' | 'completed' | 'failed';
  items_processed: number;
  error?: string;
  messages: string[];
  details: Record<string, any>;
}

export interface IngestionJob {
  job_id: string;
  status: 'pending' | 'processing' | 'completed' | 'failed';
  file_name: string;
  file_type: string;
  progress: number;
  stages: IngestionStage[];
  result?: {
    document_id: string;
    file_type: string;
    pages: number;
    pages_ocr: number;
    pages_images: number;
    parent_chunks: number;
    child_chunks: number;
    text_chunks: number;
    multimodal_chunks: number;
    image_only_chunks: number;
    entities: number;
    relations: number;
  };
  error?: string;
  created_at: string;
  updated_at: string;
}

export interface Document {
  id: string;
  tenant_id: string;
  file_name: string;
  collection: string;
  title: string;
  status: string;
  chunk_count: number;
  created_at: string;
  has_file: boolean;
  download_url?: string;
}

export interface GraphNode {
  id: string;
  name: string;
  type: string;
  mentions: number;
}

export interface GraphEdge {
  id: string;
  source: string;
  target: string;
  type: string;
  confidence?: number;
}

export interface GraphData {
  nodes: GraphNode[];
  edges: GraphEdge[];
  stats: {
    total_nodes: number;
    total_edges: number;
    entity_types: string[];
  };
}

export interface DatabaseStats {
  documents: number;
  parent_chunks: number;
  child_chunks: number;
  entities: number;
  relations: number;
}
```

---

## Support

For issues, questions, or feature requests, please refer to the project documentation or contact the development team.
