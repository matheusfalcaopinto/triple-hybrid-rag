-- Additive schema baseline generated from versioned migrations.

-- ═══════════════════════════════════════════════════════════════════════════════
-- TRIPLE-HYBRID-RAG DATABASE SCHEMA
-- PostgreSQL + pgvector for the Ultimate RAG System
-- ═══════════════════════════════════════════════════════════════════════════════

-- Extensions
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS pg_trgm;  -- For fuzzy text matching

-- ═══════════════════════════════════════════════════════════════════════════════
-- DOCUMENTS
-- ═══════════════════════════════════════════════════════════════════════════════

CREATE TABLE IF NOT EXISTS rag_documents (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    tenant_id TEXT NOT NULL,
    hash_sha256 TEXT NOT NULL,
    file_name TEXT NOT NULL,
    file_path TEXT,
    mime_type TEXT,
    collection TEXT DEFAULT 'general',
    title TEXT,
    tags TEXT[] DEFAULT '{}'::TEXT[],
    ingestion_status TEXT DEFAULT 'pending',
    error_message TEXT,
    metadata JSONB DEFAULT '{}'::JSONB,
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP NOT NULL,
    updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP NOT NULL
);

-- Unique constraint: one document per tenant+hash
CREATE UNIQUE INDEX IF NOT EXISTS rag_documents_tenant_hash_uq
    ON rag_documents (tenant_id, hash_sha256);

-- Index for collection filtering
CREATE INDEX IF NOT EXISTS rag_documents_collection_idx
    ON rag_documents (tenant_id, collection);

-- Index for status filtering
CREATE INDEX IF NOT EXISTS rag_documents_status_idx
    ON rag_documents (tenant_id, ingestion_status);

-- ═══════════════════════════════════════════════════════════════════════════════
-- PARENT CHUNKS (Context Units)
-- ═══════════════════════════════════════════════════════════════════════════════

CREATE TABLE IF NOT EXISTS rag_parent_chunks (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    document_id UUID NOT NULL REFERENCES rag_documents(id) ON DELETE CASCADE,
    tenant_id TEXT NOT NULL,
    index_in_document INT NOT NULL,
    text TEXT NOT NULL,
    token_count INT,
    page_start INT,
    page_end INT,
    section_heading TEXT,
    ocr_confidence REAL,
    metadata JSONB DEFAULT '{}'::JSONB,
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP NOT NULL
);

-- Index for document ordering
CREATE INDEX IF NOT EXISTS rag_parent_chunks_doc_idx
    ON rag_parent_chunks (document_id, index_in_document);

-- Index for tenant filtering
CREATE INDEX IF NOT EXISTS rag_parent_chunks_tenant_idx
    ON rag_parent_chunks (tenant_id);

-- ═══════════════════════════════════════════════════════════════════════════════
-- CHILD CHUNKS (Retrieval Units)
-- ═══════════════════════════════════════════════════════════════════════════════

CREATE TABLE IF NOT EXISTS rag_child_chunks (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    parent_id UUID NOT NULL REFERENCES rag_parent_chunks(id) ON DELETE CASCADE,
    document_id UUID NOT NULL REFERENCES rag_documents(id) ON DELETE CASCADE,
    tenant_id TEXT NOT NULL,
    index_in_parent INT NOT NULL,
    text TEXT NOT NULL,
    token_count INT,
    start_char_offset INT,
    end_char_offset INT,
    page INT,
    modality TEXT DEFAULT 'text',
    content_hash TEXT NOT NULL,
    
    -- Text embedding (1024d, Matryoshka truncated from 4096d)
    embedding_1024 VECTOR(1024),
    
    -- Image embedding for multimodal (1024d)
    image_embedding_1024 VECTOR(1024),
    
    -- Raw image data for multimodal chunks
    image_data BYTEA,
    
    metadata JSONB DEFAULT '{}'::JSONB,
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP NOT NULL
);

-- Unique constraint: prevent duplicate chunks
CREATE UNIQUE INDEX IF NOT EXISTS rag_child_chunks_tenant_hash_uq
    ON rag_child_chunks (tenant_id, content_hash);

-- Index for parent/document ordering
CREATE INDEX IF NOT EXISTS rag_child_chunks_doc_idx
    ON rag_child_chunks (document_id, parent_id, index_in_parent);

-- Index for tenant+document filtering
CREATE INDEX IF NOT EXISTS rag_child_chunks_tenant_doc_idx
    ON rag_child_chunks (tenant_id, document_id);

-- Index for page filtering
CREATE INDEX IF NOT EXISTS rag_child_chunks_page_idx
    ON rag_child_chunks (tenant_id, page);

-- Full-text search index (GIN for fast FTS)
CREATE INDEX IF NOT EXISTS rag_child_chunks_fts_idx
    ON rag_child_chunks USING GIN (to_tsvector('english', text));

-- HNSW index for text vector search (cosine distance)
CREATE INDEX IF NOT EXISTS rag_child_chunks_embedding_hnsw_idx
    ON rag_child_chunks USING hnsw (embedding_1024 vector_cosine_ops)
    WITH (m = 16, ef_construction = 100);

-- HNSW index for image vector search (cosine distance)
CREATE INDEX IF NOT EXISTS rag_child_chunks_image_embedding_hnsw_idx
    ON rag_child_chunks USING hnsw (image_embedding_1024 vector_cosine_ops)
    WITH (m = 16, ef_construction = 100)
    WHERE image_embedding_1024 IS NOT NULL;

-- ═══════════════════════════════════════════════════════════════════════════════
-- ENTITIES (Knowledge Graph Nodes)
-- ═══════════════════════════════════════════════════════════════════════════════

CREATE TABLE IF NOT EXISTS rag_entities (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    tenant_id TEXT NOT NULL,
    document_id UUID REFERENCES rag_documents(id) ON DELETE CASCADE,
    entity_type TEXT NOT NULL,
    name TEXT NOT NULL,
    canonical_name TEXT NOT NULL,
    description TEXT,
    metadata JSONB DEFAULT '{}'::JSONB,
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP NOT NULL
);

-- Unique constraint: one canonical entity per tenant
CREATE UNIQUE INDEX IF NOT EXISTS rag_entities_tenant_canonical_uq
    ON rag_entities (tenant_id, canonical_name);

-- Index for type filtering
CREATE INDEX IF NOT EXISTS rag_entities_type_idx
    ON rag_entities (tenant_id, entity_type);

-- Trigram index for fuzzy name search
CREATE INDEX IF NOT EXISTS rag_entities_name_trgm_idx
    ON rag_entities USING GIN (name gin_trgm_ops);

-- ═══════════════════════════════════════════════════════════════════════════════
-- RELATIONS (Knowledge Graph Edges)
-- ═══════════════════════════════════════════════════════════════════════════════

CREATE TABLE IF NOT EXISTS rag_relations (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    tenant_id TEXT NOT NULL,
    document_id UUID REFERENCES rag_documents(id) ON DELETE CASCADE,
    relation_type TEXT NOT NULL,
    subject_entity_id UUID NOT NULL REFERENCES rag_entities(id) ON DELETE CASCADE,
    object_entity_id UUID NOT NULL REFERENCES rag_entities(id) ON DELETE CASCADE,
    confidence REAL DEFAULT 1.0,
    source_parent_id UUID REFERENCES rag_parent_chunks(id) ON DELETE SET NULL,
    metadata JSONB DEFAULT '{}'::JSONB,
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP NOT NULL
);

-- Index for entity lookup
CREATE INDEX IF NOT EXISTS rag_relations_subject_idx
    ON rag_relations (subject_entity_id);

CREATE INDEX IF NOT EXISTS rag_relations_object_idx
    ON rag_relations (object_entity_id);

-- Index for relation type filtering
CREATE INDEX IF NOT EXISTS rag_relations_type_idx
    ON rag_relations (tenant_id, relation_type);

-- ═══════════════════════════════════════════════════════════════════════════════
-- ENTITY MENTIONS (Links Entities to Chunks)
-- ═══════════════════════════════════════════════════════════════════════════════

CREATE TABLE IF NOT EXISTS rag_entity_mentions (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    tenant_id TEXT NOT NULL DEFAULT 'default',
    entity_id UUID NOT NULL REFERENCES rag_entities(id) ON DELETE CASCADE,
    parent_chunk_id UUID REFERENCES rag_parent_chunks(id) ON DELETE SET NULL,
    child_chunk_id UUID REFERENCES rag_child_chunks(id) ON DELETE SET NULL,
    document_id UUID REFERENCES rag_documents(id) ON DELETE CASCADE,
    mention_text TEXT NOT NULL,
    confidence REAL DEFAULT 1.0,
    char_start INT,
    char_end INT,
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP NOT NULL
);

-- Index for entity lookup
CREATE INDEX IF NOT EXISTS rag_entity_mentions_entity_idx
    ON rag_entity_mentions (entity_id);

-- Index for chunk lookup
CREATE INDEX IF NOT EXISTS rag_entity_mentions_chunk_idx
    ON rag_entity_mentions (child_chunk_id);

-- ═══════════════════════════════════════════════════════════════════════════════
-- RETRIEVAL FUNCTIONS (RPCs)
-- ═══════════════════════════════════════════════════════════════════════════════

-- Lexical (BM25-style) search using ts_rank_cd
CREATE OR REPLACE FUNCTION rag_lexical_search(
    p_tenant_id TEXT,
    p_query TEXT,
    p_limit INT DEFAULT 50,
    p_collection TEXT DEFAULT NULL
)
RETURNS TABLE (
    child_id UUID,
    parent_id UUID,
    document_id UUID,
    text TEXT,
    page INT,
    modality TEXT,
    rank REAL
)
LANGUAGE SQL
STABLE
AS $$
    SELECT
        c.id AS child_id,
        c.parent_id,
        c.document_id,
        c.text,
        c.page,
        c.modality,
        ts_rank_cd(to_tsvector('english', c.text), plainto_tsquery('english', p_query)) AS rank
    FROM rag_child_chunks c
    JOIN rag_documents d ON d.id = c.document_id
    WHERE c.tenant_id = p_tenant_id
      AND (p_collection IS NULL OR d.collection = p_collection)
      AND to_tsvector('english', c.text) @@ plainto_tsquery('english', p_query)
    ORDER BY rank DESC
    LIMIT p_limit;
$$;

-- Semantic (vector) search using HNSW
CREATE OR REPLACE FUNCTION rag_semantic_search(
    p_tenant_id TEXT,
    p_embedding VECTOR(1024),
    p_limit INT DEFAULT 100,
    p_collection TEXT DEFAULT NULL
)
RETURNS TABLE (
    child_id UUID,
    parent_id UUID,
    document_id UUID,
    text TEXT,
    page INT,
    modality TEXT,
    similarity REAL
)
LANGUAGE SQL
STABLE
AS $$
    SELECT
        c.id AS child_id,
        c.parent_id,
        c.document_id,
        c.text,
        c.page,
        c.modality,
        (1 - (c.embedding_1024 <=> p_embedding))::REAL AS similarity
    FROM rag_child_chunks c
    JOIN rag_documents d ON d.id = c.document_id
    WHERE c.tenant_id = p_tenant_id
      AND c.embedding_1024 IS NOT NULL
      AND (p_collection IS NULL OR d.collection = p_collection)
    ORDER BY c.embedding_1024 <=> p_embedding
    LIMIT p_limit;
$$;

-- Image semantic search (multimodal)
CREATE OR REPLACE FUNCTION rag_image_semantic_search(
    p_tenant_id TEXT,
    p_embedding VECTOR(1024),
    p_limit INT DEFAULT 50,
    p_collection TEXT DEFAULT NULL
)
RETURNS TABLE (
    child_id UUID,
    parent_id UUID,
    document_id UUID,
    text TEXT,
    page INT,
    modality TEXT,
    similarity REAL
)
LANGUAGE SQL
STABLE
AS $$
    SELECT
        c.id AS child_id,
        c.parent_id,
        c.document_id,
        c.text,
        c.page,
        c.modality,
        (1 - (c.image_embedding_1024 <=> p_embedding))::REAL AS similarity
    FROM rag_child_chunks c
    JOIN rag_documents d ON d.id = c.document_id
    WHERE c.tenant_id = p_tenant_id
      AND c.image_embedding_1024 IS NOT NULL
      AND (p_collection IS NULL OR d.collection = p_collection)
    ORDER BY c.image_embedding_1024 <=> p_embedding
    LIMIT p_limit;
$$;

-- Get parent chunk with all children
CREATE OR REPLACE FUNCTION rag_get_parent_with_children(
    p_parent_id UUID
)
RETURNS TABLE (
    parent_id UUID,
    parent_text TEXT,
    parent_page_start INT,
    parent_page_end INT,
    parent_section TEXT,
    child_id UUID,
    child_text TEXT,
    child_page INT,
    child_modality TEXT
)
LANGUAGE SQL
STABLE
AS $$
    SELECT
        p.id AS parent_id,
        p.text AS parent_text,
        p.page_start AS parent_page_start,
        p.page_end AS parent_page_end,
        p.section_heading AS parent_section,
        c.id AS child_id,
        c.text AS child_text,
        c.page AS child_page,
        c.modality AS child_modality
    FROM rag_parent_chunks p
    LEFT JOIN rag_child_chunks c ON c.parent_id = p.id
    WHERE p.id = p_parent_id
    ORDER BY c.index_in_parent;
$$;

-- ═══════════════════════════════════════════════════════════════════════════════
-- TRIGGERS (Auto-update timestamps)
-- ═══════════════════════════════════════════════════════════════════════════════

CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = CURRENT_TIMESTAMP;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS update_rag_documents_updated_at ON rag_documents;
CREATE TRIGGER update_rag_documents_updated_at
    BEFORE UPDATE ON rag_documents
    FOR EACH ROW
    EXECUTE FUNCTION update_updated_at_column();

-- ═══════════════════════════════════════════════════════════════════════════════
-- Migration: rag-studio-providers-recovery (Wave 1)
-- ═══════════════════════════════════════════════════════════════════════════════

-- Migration 2026-06: Added provider_kind and kind-specific columns.
-- provider_kind: 'llm' | 'embedding' | 'reranker' — category of provider
-- dimensions: embedding output dimension (e.g., 1024 for jina-embeddings-v4)
-- task_query: task label for query embeddings (e.g., 'retrieval.query')
-- task_passage: task label for document embeddings (e.g., 'retrieval.passage')
-- top_n: default top-N for reranker results
-- Index changed from (tenant_id) to (tenant_id, provider_kind) for per-kind active profiles.

DROP INDEX IF EXISTS rag_llm_provider_profiles_active_uq;

-- LLM provider configuration profiles (unified: llm, embedding, reranker)
CREATE TABLE IF NOT EXISTS rag_llm_provider_profiles (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    tenant_id TEXT NOT NULL,
    provider_type TEXT,
    provider_kind TEXT NOT NULL DEFAULT 'llm',
    display_name TEXT,
    base_url TEXT,
    model TEXT,
    config JSONB DEFAULT '{}'::JSONB,
    secret_ciphertext TEXT,
    secret_key_id TEXT,
    has_api_key BOOLEAN DEFAULT FALSE,
    secret_updated_at TIMESTAMPTZ,
    is_active BOOLEAN DEFAULT TRUE,
    readiness_payload JSONB DEFAULT '{}'::JSONB,
    readiness_status TEXT,
    readiness_checked_at TIMESTAMPTZ,
    source TEXT,
    source_fingerprint TEXT,
    dimensions INTEGER,
    task_query TEXT,
    task_passage TEXT,
    top_n INTEGER,
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP NOT NULL,
    updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP NOT NULL,
    deleted_at TIMESTAMPTZ
);

-- Only one active profile per tenant per provider_kind
CREATE UNIQUE INDEX IF NOT EXISTS rag_llm_provider_profiles_active_uq
    ON rag_llm_provider_profiles (tenant_id, provider_kind)
    WHERE is_active = TRUE AND deleted_at IS NULL;

-- Unique display name per tenant for non-deleted profiles
CREATE UNIQUE INDEX IF NOT EXISTS rag_llm_provider_profiles_name_uq
    ON rag_llm_provider_profiles (tenant_id, display_name)
    WHERE deleted_at IS NULL;

-- Evidence links extracted from documents
CREATE TABLE IF NOT EXISTS rag_evidence_links (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    tenant_id TEXT NOT NULL,
    document_id UUID,
    page_no INT,
    chunk_id UUID,
    span_start INT,
    span_end INT,
    evidence_text TEXT,
    owner_type TEXT,
    owner_id UUID,
    extractor_id TEXT,
    confidence FLOAT,
    checksum TEXT,
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP NOT NULL
);

-- Index for tenant+document evidence lookups
CREATE INDEX IF NOT EXISTS rag_evidence_links_doc_idx
    ON rag_evidence_links (tenant_id, document_id);

-- Index for owner-based evidence lookups
CREATE INDEX IF NOT EXISTS rag_evidence_links_owner_idx
    ON rag_evidence_links (owner_type, owner_id);

-- Candidate facts (extracted relations pending review before promotion)
CREATE TABLE IF NOT EXISTS rag_candidate_facts (
    fact_id UUID NOT NULL,
    tenant_id TEXT NOT NULL,
    document_id UUID,
    chunk_id UUID,
    subject TEXT NOT NULL,
    predicate TEXT NOT NULL,
    object_value TEXT NOT NULL,
    confidence FLOAT,
    extractor_id TEXT,
    model_id TEXT,
    provider TEXT,
    canonical_subject TEXT,
    canonical_predicate TEXT,
    canonical_object TEXT,
    status TEXT DEFAULT 'candidate_pending',
    promoted_relation_id UUID,
    review_required BOOLEAN DEFAULT FALSE,
    reviewed_by TEXT,
    reviewed_at TIMESTAMPTZ,
    deleted_at TIMESTAMPTZ,
    metadata JSONB DEFAULT '{}'::JSONB,
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP NOT NULL,
    updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP NOT NULL,
    PRIMARY KEY (tenant_id, fact_id)
);

-- Index for review queue filtering
CREATE INDEX IF NOT EXISTS rag_candidate_facts_status_idx
    ON rag_candidate_facts (tenant_id, status);

CREATE INDEX IF NOT EXISTS rag_candidate_facts_object_idx
    ON rag_candidate_facts (tenant_id, canonical_object);

-- Index for bitemporal queries
CREATE INDEX IF NOT EXISTS rag_candidate_facts_bitemporal_idx
    ON rag_candidate_facts (tenant_id, created_at, updated_at);

-- Claims (factual statements extracted from evidence)
CREATE TABLE IF NOT EXISTS rag_claims (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    tenant_id TEXT NOT NULL,
    claim_text TEXT,
    status TEXT DEFAULT 'pending',
    confidence FLOAT,
    subject TEXT,
    predicate TEXT,
    object_value TEXT,
    canonical_subject TEXT,
    canonical_predicate TEXT,
    canonical_object TEXT,
    lifecycle_status TEXT DEFAULT 'active',
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP NOT NULL,
    updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP NOT NULL
);

-- Index for tenant+status filtering
CREATE INDEX IF NOT EXISTS rag_claims_status_idx
    ON rag_claims (tenant_id, status);

-- Index for tenant+lifecycle filtering
CREATE INDEX IF NOT EXISTS rag_claims_lifecycle_idx
    ON rag_claims (tenant_id, lifecycle_status);

-- Claim chains (relationships between claims)
CREATE TABLE IF NOT EXISTS rag_claim_chains (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    tenant_id TEXT NOT NULL,
    claim_id UUID REFERENCES rag_claims(id) ON DELETE CASCADE,
    related_claim_id UUID,
    link_type TEXT,
    confidence FLOAT,
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP NOT NULL
);

-- Index for claim chain lookups
CREATE INDEX IF NOT EXISTS rag_claim_chains_claim_idx
    ON rag_claim_chains (claim_id);

CREATE INDEX IF NOT EXISTS rag_claim_chains_related_idx
    ON rag_claim_chains (related_claim_id);

-- Claim-evidence links
CREATE TABLE IF NOT EXISTS rag_claim_links (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    tenant_id TEXT NOT NULL,
    claim_id UUID REFERENCES rag_claims(id) ON DELETE CASCADE,
    evidence_id UUID REFERENCES rag_evidence_links(id) ON DELETE CASCADE,
    candidate_fact_id UUID,
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP NOT NULL
);

-- Index for claim-evidence lookups
CREATE INDEX IF NOT EXISTS rag_claim_links_claim_idx
    ON rag_claim_links (claim_id);

CREATE INDEX IF NOT EXISTS rag_claim_links_evidence_idx
    ON rag_claim_links (evidence_id);

-- Answer citations
CREATE TABLE IF NOT EXISTS rag_answer_citations (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    tenant_id TEXT NOT NULL,
    query_trace_id TEXT,
    result_id UUID,
    citation_label TEXT,
    evidence_id UUID REFERENCES rag_evidence_links(id) ON DELETE SET NULL,
    text_snippet TEXT,
    span_start INT,
    span_end INT,
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP NOT NULL
);

-- Index for query trace lookups
CREATE INDEX IF NOT EXISTS rag_answer_citations_trace_idx
    ON rag_answer_citations (tenant_id, query_trace_id);

-- Audit events
CREATE TABLE IF NOT EXISTS rag_audit_events (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    tenant_id TEXT NOT NULL,
    event_type TEXT,
    target_table TEXT,
    target_id UUID,
    actor TEXT,
    payload JSONB DEFAULT '{}'::JSONB,
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP NOT NULL
);

-- Index for audit event lookups by target
CREATE INDEX IF NOT EXISTS rag_audit_events_target_idx
    ON rag_audit_events (tenant_id, target_table, target_id);

-- ═══════════════════════════════════════════════════════════════════════════════
-- QUERY TRACES (Query History & Replay)
-- ═══════════════════════════════════════════════════════════════════════════════

CREATE TABLE IF NOT EXISTS rag_query_traces (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    trace_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    user_id TEXT,
    query_text TEXT NOT NULL,
    collection TEXT,
    top_k INT DEFAULT 10,
    results_json JSONB DEFAULT '{}'::JSONB,
    provider_metadata JSONB DEFAULT '{}'::JSONB,
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP NOT NULL
);

-- Index for tenant-scoped query trace lookups
CREATE INDEX IF NOT EXISTS rag_query_traces_tenant_idx
    ON rag_query_traces (tenant_id);

-- Index for trace_id lookups
CREATE INDEX IF NOT EXISTS rag_query_traces_trace_idx
    ON rag_query_traces (trace_id);

-- Index for chronological ordering by tenant
CREATE INDEX IF NOT EXISTS rag_query_traces_created_idx
    ON rag_query_traces (tenant_id, created_at DESC);

-- ═══════════════════════════════════════════════════════════════════════════════
-- MULTI-TENANT USER & SESSION MANAGEMENT
-- ═══════════════════════════════════════════════════════════════════════════════

-- Users (authentication)
CREATE TABLE IF NOT EXISTS rag_users (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    email TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    display_name TEXT,
    is_admin BOOLEAN DEFAULT false,
    password_changed_at TIMESTAMPTZ DEFAULT now(),
    created_at TIMESTAMPTZ DEFAULT now(),
    updated_at TIMESTAMPTZ DEFAULT now(),
    UNIQUE(email)
);

-- Tenants (organizations)
CREATE TABLE IF NOT EXISTS rag_tenants (
    id TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    config JSONB DEFAULT '{}'::JSONB,
    is_active BOOLEAN DEFAULT true,
    created_by_user_id UUID REFERENCES rag_users(id),
    created_at TIMESTAMPTZ DEFAULT now(),
    updated_at TIMESTAMPTZ DEFAULT now(),
    UNIQUE(id, display_name)
);

-- User-tenant memberships
CREATE TABLE IF NOT EXISTS rag_user_tenant_memberships (
    user_id UUID NOT NULL REFERENCES rag_users(id) ON DELETE CASCADE,
    tenant_id TEXT NOT NULL REFERENCES rag_tenants(id) ON DELETE CASCADE,
    role TEXT DEFAULT 'member' CHECK (role IN ('owner', 'member')),
    joined_at TIMESTAMPTZ DEFAULT now(),
    PRIMARY KEY (user_id, tenant_id)
);

-- Session state
CREATE TABLE IF NOT EXISTS rag_session_state (
    session_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    user_id UUID REFERENCES rag_users(id),
    subject_id TEXT NOT NULL,
    state JSONB DEFAULT '{}'::JSONB,
    metadata JSONB DEFAULT '{}'::JSONB,
    last_trace_id TEXT,
    expires_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ DEFAULT now(),
    updated_at TIMESTAMPTZ DEFAULT now(),
    PRIMARY KEY (session_id, tenant_id)
);

-- Indexes for new tables
CREATE INDEX IF NOT EXISTS idx_rag_users_email
    ON rag_users (email);

CREATE INDEX IF NOT EXISTS idx_rag_tenants_active
    ON rag_tenants (is_active)
    WHERE is_active;

CREATE INDEX IF NOT EXISTS idx_rag_memberships_user
    ON rag_user_tenant_memberships (user_id);

CREATE INDEX IF NOT EXISTS idx_rag_memberships_tenant
    ON rag_user_tenant_memberships (tenant_id);

CREATE INDEX IF NOT EXISTS idx_rag_session_expires
    ON rag_session_state (expires_at)
    WHERE expires_at IS NOT NULL;

-- Triggers for auto-updating updated_at on new tables
DROP TRIGGER IF EXISTS update_rag_users_updated_at ON rag_users;
DROP TRIGGER IF EXISTS update_rag_users_updated_at ON rag_users;
CREATE TRIGGER update_rag_users_updated_at
    BEFORE UPDATE ON rag_users
    FOR EACH ROW
    EXECUTE FUNCTION update_updated_at_column();

DROP TRIGGER IF EXISTS update_rag_tenants_updated_at ON rag_tenants;
DROP TRIGGER IF EXISTS update_rag_tenants_updated_at ON rag_tenants;
CREATE TRIGGER update_rag_tenants_updated_at
    BEFORE UPDATE ON rag_tenants
    FOR EACH ROW
    EXECUTE FUNCTION update_updated_at_column();


-- Additive provenance and durable runtime contracts. No inferred backfill.

ALTER TABLE rag_documents ADD COLUMN IF NOT EXISTS source_id TEXT;
ALTER TABLE rag_documents ADD COLUMN IF NOT EXISTS source_kind TEXT;
ALTER TABLE rag_documents ADD COLUMN IF NOT EXISTS canonical_source TEXT;
ALTER TABLE rag_documents ADD COLUMN IF NOT EXISTS identity_contract TEXT;
CREATE UNIQUE INDEX IF NOT EXISTS rag_documents_tenant_id_uq ON rag_documents(tenant_id,id);
CREATE UNIQUE INDEX IF NOT EXISTS rag_parent_chunks_tenant_id_uq ON rag_parent_chunks(tenant_id,id);
CREATE UNIQUE INDEX IF NOT EXISTS rag_child_chunks_tenant_id_uq ON rag_child_chunks(tenant_id,id);
CREATE UNIQUE INDEX IF NOT EXISTS rag_evidence_links_tenant_id_uq ON rag_evidence_links(tenant_id,id);
CREATE UNIQUE INDEX IF NOT EXISTS rag_claims_tenant_id_uq ON rag_claims(tenant_id,id);
CREATE UNIQUE INDEX IF NOT EXISTS rag_entities_tenant_id_uq ON rag_entities(tenant_id,id);
CREATE UNIQUE INDEX IF NOT EXISTS rag_parent_chunks_tenant_doc_id_uq ON rag_parent_chunks(tenant_id,document_id,id);
CREATE TABLE IF NOT EXISTS rag_document_sources (
 tenant_id TEXT NOT NULL, document_id UUID NOT NULL, source_id TEXT NOT NULL,
 source_kind TEXT NOT NULL, canonical_source TEXT NOT NULL, file_name TEXT, file_path TEXT,
 metadata JSONB NOT NULL DEFAULT '{}', created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
 PRIMARY KEY(tenant_id,document_id,source_id),
 FOREIGN KEY(tenant_id,document_id) REFERENCES rag_documents(tenant_id,id)
);
CREATE TABLE IF NOT EXISTS rag_document_collections (
 tenant_id TEXT NOT NULL, document_id UUID NOT NULL, collection TEXT NOT NULL,
 created_at TIMESTAMPTZ NOT NULL DEFAULT now(), PRIMARY KEY(tenant_id,document_id,collection),
 FOREIGN KEY(tenant_id,document_id) REFERENCES rag_documents(tenant_id,id)
);
-- Only the collection actually stored on each legacy row is known.
INSERT INTO rag_document_collections(tenant_id,document_id,collection)
 SELECT tenant_id,id,collection FROM rag_documents WHERE collection IS NOT NULL
 ON CONFLICT DO NOTHING;
CREATE TABLE IF NOT EXISTS rag_chunk_occurrences (
 id UUID PRIMARY KEY, tenant_id TEXT NOT NULL, occurrence_key TEXT NOT NULL,
 document_id UUID NOT NULL, parent_id UUID NOT NULL, chunk_id UUID NOT NULL,
 index_in_document INTEGER NOT NULL, index_in_parent INTEGER NOT NULL,
 chunker_version TEXT NOT NULL, start_char_offset INTEGER, end_char_offset INTEGER,
 page INTEGER, metadata JSONB NOT NULL DEFAULT '{}', created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
 UNIQUE(tenant_id,occurrence_key), UNIQUE(tenant_id,id),
 FOREIGN KEY(tenant_id,document_id,parent_id) REFERENCES rag_parent_chunks(tenant_id,document_id,id),
 FOREIGN KEY(tenant_id,chunk_id) REFERENCES rag_child_chunks(tenant_id,id),
 CHECK(index_in_document >= 0 AND index_in_parent >= 0),
 CHECK(start_char_offset IS NULL OR start_char_offset >= 0),
 CHECK(end_char_offset IS NULL OR end_char_offset >= start_char_offset)
);
CREATE INDEX IF NOT EXISTS rag_chunk_occurrences_content_idx ON rag_chunk_occurrences(tenant_id,chunk_id);
CREATE INDEX IF NOT EXISTS rag_chunk_occurrences_document_idx ON rag_chunk_occurrences(tenant_id,document_id,index_in_document);
CREATE TABLE IF NOT EXISTS rag_document_receipts (
 tenant_id TEXT NOT NULL, document_id UUID NOT NULL, source_uri TEXT NOT NULL, checksum TEXT NOT NULL,
 mime_type TEXT, language TEXT, version TEXT, status TEXT NOT NULL, access_policy_id TEXT,
 object_ref TEXT, metadata JSONB NOT NULL DEFAULT '{}', created_at TIMESTAMP NOT NULL DEFAULT now(),
 updated_at TIMESTAMP NOT NULL DEFAULT now(), PRIMARY KEY(tenant_id,document_id),
 FOREIGN KEY(tenant_id,document_id) REFERENCES rag_documents(tenant_id,id)
);
CREATE TABLE IF NOT EXISTS rag_page_artifacts (
 tenant_id TEXT NOT NULL, artifact_id TEXT NOT NULL, document_id UUID NOT NULL,
 payload JSONB NOT NULL, created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
 PRIMARY KEY(tenant_id,artifact_id), FOREIGN KEY(tenant_id,document_id) REFERENCES rag_documents(tenant_id,id)
);
CREATE TABLE IF NOT EXISTS rag_chunk_artifacts (
 tenant_id TEXT NOT NULL, chunk_id TEXT NOT NULL, document_id UUID NOT NULL,
 occurrence_id UUID, payload JSONB NOT NULL, created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
 PRIMARY KEY(tenant_id,chunk_id), FOREIGN KEY(tenant_id,document_id) REFERENCES rag_documents(tenant_id,id),
 FOREIGN KEY(tenant_id,occurrence_id) REFERENCES rag_chunk_occurrences(tenant_id,id)
);
CREATE TABLE IF NOT EXISTS rag_embedding_artifacts (
 tenant_id TEXT NOT NULL, embedding_id TEXT NOT NULL, chunk_id TEXT NOT NULL,
 content_hash TEXT NOT NULL, provider TEXT NOT NULL, model_id TEXT NOT NULL,
 model_revision TEXT NOT NULL, dimensions INTEGER NOT NULL CHECK(dimensions > 0),
 modality TEXT NOT NULL, payload JSONB NOT NULL, embedding_vector VECTOR, created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
 PRIMARY KEY(tenant_id,embedding_id),
 CHECK (embedding_vector IS NULL OR vector_dims(embedding_vector) = dimensions)
);
CREATE INDEX IF NOT EXISTS rag_embedding_artifacts_reuse_idx ON rag_embedding_artifacts
 (tenant_id,content_hash,provider,model_id,model_revision,dimensions,modality);
CREATE INDEX IF NOT EXISTS rag_embedding_artifacts_identity_vector_idx ON rag_embedding_artifacts
 (tenant_id,provider,model_id,model_revision,dimensions,modality,content_hash)
 WHERE embedding_vector IS NOT NULL;

ALTER TABLE rag_evidence_links ADD COLUMN IF NOT EXISTS evidence_id TEXT;
ALTER TABLE rag_evidence_links ADD COLUMN IF NOT EXISTS owner_public_id TEXT;
ALTER TABLE rag_evidence_links ADD COLUMN IF NOT EXISTS page_start INTEGER;
ALTER TABLE rag_evidence_links ADD COLUMN IF NOT EXISTS page_end INTEGER;
ALTER TABLE rag_evidence_links ADD COLUMN IF NOT EXISTS char_start INTEGER;
ALTER TABLE rag_evidence_links ADD COLUMN IF NOT EXISTS char_end INTEGER;
ALTER TABLE rag_evidence_links ADD COLUMN IF NOT EXISTS weight DOUBLE PRECISION;
ALTER TABLE rag_evidence_links ADD COLUMN IF NOT EXISTS model_id TEXT;
ALTER TABLE rag_evidence_links ADD COLUMN IF NOT EXISTS provider TEXT;
ALTER TABLE rag_evidence_links ADD COLUMN IF NOT EXISTS provider_version TEXT;
ALTER TABLE rag_evidence_links ADD COLUMN IF NOT EXISTS citation_label TEXT;
ALTER TABLE rag_evidence_links ADD COLUMN IF NOT EXISTS metadata JSONB NOT NULL DEFAULT '{}';
ALTER TABLE rag_claims ADD COLUMN IF NOT EXISTS claim_id TEXT;
ALTER TABLE rag_claims ADD COLUMN IF NOT EXISTS normalized_claim_text TEXT;
ALTER TABLE rag_claims ADD COLUMN IF NOT EXISTS source_document_id UUID;
ALTER TABLE rag_claims ADD COLUMN IF NOT EXISTS source_chunk_id UUID;
ALTER TABLE rag_claims ADD COLUMN IF NOT EXISTS source_span_id TEXT;
ALTER TABLE rag_claims ADD COLUMN IF NOT EXISTS evidence_ids TEXT[] NOT NULL DEFAULT '{}';
ALTER TABLE rag_claims ADD COLUMN IF NOT EXISTS source_checksum TEXT;
ALTER TABLE rag_claims ADD COLUMN IF NOT EXISTS extractor_id TEXT;
ALTER TABLE rag_claims ADD COLUMN IF NOT EXISTS extractor_version TEXT;
ALTER TABLE rag_claims ADD COLUMN IF NOT EXISTS compiler_model TEXT;
ALTER TABLE rag_claims ADD COLUMN IF NOT EXISTS model_id TEXT;
ALTER TABLE rag_claims ADD COLUMN IF NOT EXISTS provider TEXT;
ALTER TABLE rag_claims ADD COLUMN IF NOT EXISTS provider_version TEXT;
ALTER TABLE rag_claims ADD COLUMN IF NOT EXISTS extraction_strategy TEXT;
ALTER TABLE rag_claims ADD COLUMN IF NOT EXISTS review_status TEXT NOT NULL DEFAULT 'pending';
ALTER TABLE rag_claims ADD COLUMN IF NOT EXISTS supersedes_claim_id TEXT;
ALTER TABLE rag_claims ADD COLUMN IF NOT EXISTS contradicts_claim_id TEXT;
ALTER TABLE rag_claims ADD COLUMN IF NOT EXISTS metadata JSONB NOT NULL DEFAULT '{}';
ALTER TABLE rag_claim_links ADD COLUMN IF NOT EXISTS link_id TEXT;
ALTER TABLE rag_claim_links ADD COLUMN IF NOT EXISTS owner_type TEXT;
ALTER TABLE rag_claim_links ADD COLUMN IF NOT EXISTS owner_id TEXT;
ALTER TABLE rag_claim_links ADD COLUMN IF NOT EXISTS public_claim_id TEXT;
ALTER TABLE rag_claim_links ADD COLUMN IF NOT EXISTS link_type TEXT;
ALTER TABLE rag_claim_links ADD COLUMN IF NOT EXISTS weight DOUBLE PRECISION;
ALTER TABLE rag_claim_links ADD COLUMN IF NOT EXISTS metadata JSONB NOT NULL DEFAULT '{}';
ALTER TABLE rag_claim_chains ADD COLUMN IF NOT EXISTS chain_id TEXT;
ALTER TABLE rag_claim_chains ADD COLUMN IF NOT EXISTS source_claim_id TEXT;
ALTER TABLE rag_claim_chains ADD COLUMN IF NOT EXISTS target_claim_id TEXT;
ALTER TABLE rag_claim_chains ADD COLUMN IF NOT EXISTS status_effect TEXT;
ALTER TABLE rag_claim_chains ADD COLUMN IF NOT EXISTS source_type TEXT;
ALTER TABLE rag_claim_chains ADD COLUMN IF NOT EXISTS source_event_id TEXT;
ALTER TABLE rag_claim_chains ADD COLUMN IF NOT EXISTS reviewer_subject_id TEXT;
ALTER TABLE rag_claim_chains ADD COLUMN IF NOT EXISTS metadata JSONB NOT NULL DEFAULT '{}';
ALTER TABLE rag_claim_chains ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ NOT NULL DEFAULT now();
ALTER TABLE rag_claim_chains ADD COLUMN IF NOT EXISTS canonical_payload_hash TEXT;
ALTER TABLE rag_answer_citations ADD COLUMN IF NOT EXISTS citation_id TEXT;
ALTER TABLE rag_answer_citations ADD COLUMN IF NOT EXISTS metadata JSONB NOT NULL DEFAULT '{}';
UPDATE rag_evidence_links SET evidence_id=id::text WHERE evidence_id IS NULL;
CREATE UNIQUE INDEX IF NOT EXISTS rag_evidence_links_public_id_uq ON rag_evidence_links(tenant_id,evidence_id);
UPDATE rag_claims SET claim_id=id::text WHERE claim_id IS NULL;
CREATE UNIQUE INDEX IF NOT EXISTS rag_claims_public_id_uq ON rag_claims(tenant_id,claim_id);
UPDATE rag_claim_links SET link_id=id::text WHERE link_id IS NULL;
CREATE UNIQUE INDEX IF NOT EXISTS rag_claim_links_public_id_uq ON rag_claim_links(tenant_id,link_id);
UPDATE rag_claim_chains SET chain_id=id::text WHERE chain_id IS NULL;
CREATE UNIQUE INDEX IF NOT EXISTS rag_claim_chains_public_id_uq ON rag_claim_chains(tenant_id,chain_id);
UPDATE rag_answer_citations SET citation_id=id::text WHERE citation_id IS NULL;
CREATE UNIQUE INDEX IF NOT EXISTS rag_answer_citations_public_id_uq ON rag_answer_citations(tenant_id,citation_id);
CREATE UNIQUE INDEX IF NOT EXISTS rag_claim_chains_event_uq ON rag_claim_chains(tenant_id,source_event_id);
ALTER TABLE rag_evidence_links ADD COLUMN IF NOT EXISTS occurrence_id UUID;
DO $$ BEGIN IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname='rag_evidence_links_occurrence_fk' AND conrelid='rag_evidence_links'::regclass) THEN
 ALTER TABLE rag_evidence_links ADD CONSTRAINT rag_evidence_links_occurrence_fk FOREIGN KEY(tenant_id,occurrence_id) REFERENCES rag_chunk_occurrences(tenant_id,id);
END IF; END $$;
ALTER TABLE rag_candidate_facts ADD COLUMN IF NOT EXISTS occurrence_id UUID;
DO $$ BEGIN IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname='rag_candidate_facts_occurrence_fk' AND conrelid='rag_candidate_facts'::regclass) THEN
 ALTER TABLE rag_candidate_facts ADD CONSTRAINT rag_candidate_facts_occurrence_fk FOREIGN KEY(tenant_id,occurrence_id) REFERENCES rag_chunk_occurrences(tenant_id,id);
END IF; END $$;
ALTER TABLE rag_answer_citations ADD COLUMN IF NOT EXISTS occurrence_id UUID;
DO $$ BEGIN IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname='rag_answer_citations_occurrence_fk' AND conrelid='rag_answer_citations'::regclass) THEN
 ALTER TABLE rag_answer_citations ADD CONSTRAINT rag_answer_citations_occurrence_fk FOREIGN KEY(tenant_id,occurrence_id) REFERENCES rag_chunk_occurrences(tenant_id,id);
END IF; END $$;
ALTER TABLE rag_claims ADD COLUMN IF NOT EXISTS occurrence_id UUID;
DO $$ BEGIN IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname='rag_claims_occurrence_fk' AND conrelid='rag_claims'::regclass) THEN
 ALTER TABLE rag_claims ADD CONSTRAINT rag_claims_occurrence_fk FOREIGN KEY(tenant_id,occurrence_id) REFERENCES rag_chunk_occurrences(tenant_id,id);
END IF; END $$;
CREATE TABLE IF NOT EXISTS rag_runtime_config_overrides (
 tenant_id TEXT NOT NULL, config_key TEXT NOT NULL, value_json JSONB NOT NULL,
 metadata JSONB NOT NULL DEFAULT '{}', set_by TEXT NOT NULL, expires_at TIMESTAMPTZ,
 created_at TIMESTAMPTZ NOT NULL DEFAULT now(), updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
 PRIMARY KEY(tenant_id,config_key)
);
CREATE TABLE IF NOT EXISTS rag_provider_readiness_snapshots (
 snapshot_id TEXT NOT NULL, tenant_id TEXT NOT NULL, provider_kind TEXT NOT NULL,
 provider_name TEXT NOT NULL, collection TEXT, ready BOOLEAN NOT NULL, status TEXT,
 endpoint_url TEXT, payload JSONB NOT NULL, metadata JSONB NOT NULL DEFAULT '{}',
 created_at TIMESTAMPTZ NOT NULL DEFAULT now(), PRIMARY KEY(tenant_id,snapshot_id)
);
CREATE INDEX IF NOT EXISTS rag_provider_readiness_latest_idx ON rag_provider_readiness_snapshots
 (tenant_id,provider_kind,provider_name,created_at DESC);
CREATE TABLE IF NOT EXISTS rag_eval_runs (
 run_id TEXT NOT NULL, tenant_id TEXT NOT NULL, suite_name TEXT NOT NULL, status TEXT NOT NULL,
 evidence_path TEXT, metrics JSONB NOT NULL DEFAULT '{}', metadata JSONB NOT NULL DEFAULT '{}',
 created_at TIMESTAMPTZ NOT NULL DEFAULT now(), PRIMARY KEY(tenant_id,run_id)
);
CREATE INDEX IF NOT EXISTS rag_eval_runs_tenant_suite_idx ON rag_eval_runs(tenant_id,suite_name,created_at DESC);
CREATE TABLE IF NOT EXISTS rag_eval_gates (
 gate_id TEXT NOT NULL, tenant_id TEXT NOT NULL, name TEXT NOT NULL, status TEXT NOT NULL,
 required_for TEXT[] NOT NULL DEFAULT '{}', latest_run_id TEXT, metrics JSONB NOT NULL DEFAULT '{}',
 metadata JSONB NOT NULL DEFAULT '{}', created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
 updated_at TIMESTAMPTZ NOT NULL DEFAULT now(), PRIMARY KEY(tenant_id,gate_id), UNIQUE(tenant_id,name),
 FOREIGN KEY(tenant_id,latest_run_id) REFERENCES rag_eval_runs(tenant_id,run_id)
);
CREATE TABLE IF NOT EXISTS rag_workflow_jobs (
 job_id TEXT NOT NULL, tenant_id TEXT NOT NULL, workflow_name TEXT NOT NULL, status TEXT NOT NULL,
 active_step TEXT, completed_steps JSONB NOT NULL DEFAULT '[]', payload JSONB NOT NULL DEFAULT '{}',
 metadata JSONB NOT NULL DEFAULT '{}', attempts JSONB NOT NULL DEFAULT '{}', error TEXT,
 max_attempts INTEGER NOT NULL DEFAULT 3, created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
 updated_at TIMESTAMPTZ NOT NULL DEFAULT now(), PRIMARY KEY(tenant_id,job_id)
);
CREATE INDEX IF NOT EXISTS rag_workflow_jobs_resume_idx ON rag_workflow_jobs(tenant_id,workflow_name,status);
CREATE TABLE IF NOT EXISTS rag_dashboard_feedback (
 feedback_id TEXT NOT NULL, tenant_id TEXT NOT NULL, trace_id TEXT, subject TEXT,
 target_kind TEXT, target_id TEXT, rating DOUBLE PRECISION, outcome TEXT, comment TEXT,
 metadata JSONB NOT NULL DEFAULT '{}', created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
 PRIMARY KEY(tenant_id,feedback_id)
);
CREATE TABLE IF NOT EXISTS rag_ontology_suggestions (
 id UUID PRIMARY KEY, tenant_id TEXT NOT NULL, label TEXT NOT NULL, label_kind TEXT NOT NULL,
 normalized_label TEXT NOT NULL, definition TEXT, examples JSONB NOT NULL DEFAULT '[]',
 confidence DOUBLE PRECISION, status TEXT NOT NULL, source TEXT, source_chunk_id UUID,
 ontology_version TEXT, metadata JSONB NOT NULL DEFAULT '{}', domain TEXT,
 created_at TIMESTAMPTZ NOT NULL DEFAULT now(), updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
 UNIQUE(tenant_id,label_kind,normalized_label)
);
CREATE TABLE IF NOT EXISTS rag_temporal_memory (
 memory_id TEXT NOT NULL, tenant_id TEXT NOT NULL, subject_id TEXT NOT NULL, scope TEXT NOT NULL,
 status TEXT NOT NULL, text TEXT NOT NULL, fact_key TEXT, fact_value TEXT, session_id TEXT,
 agent_id TEXT, source_trace_id TEXT, confidence DOUBLE PRECISION, evidence_links JSONB NOT NULL DEFAULT '[]',
 compression JSONB NOT NULL DEFAULT '{}', contradiction JSONB NOT NULL DEFAULT '{}', retention JSONB NOT NULL DEFAULT '{}',
 metadata JSONB NOT NULL DEFAULT '{}', created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
 updated_at TIMESTAMPTZ NOT NULL DEFAULT now(), expires_at TIMESTAMPTZ, deleted_at TIMESTAMPTZ,
 PRIMARY KEY(tenant_id,memory_id)
);



-- Content and durable state fail closed without a transaction-local tenant.
-- Identity discovery is intentionally separate from content authorization.
DO $$
DECLARE item RECORD;
BEGIN
 FOR item IN SELECT c.table_name FROM information_schema.columns c
   WHERE c.table_schema='public' AND c.column_name='tenant_id'
   AND c.table_name NOT IN ('rag_user_tenant_memberships')
   AND EXISTS (SELECT 1 FROM pg_tables t WHERE t.schemaname='public' AND t.tablename=c.table_name)
 LOOP
   EXECUTE format('ALTER TABLE %I ENABLE ROW LEVEL SECURITY',item.table_name);
   EXECUTE format('ALTER TABLE %I FORCE ROW LEVEL SECURITY',item.table_name);
   IF NOT EXISTS(SELECT 1 FROM pg_policies WHERE schemaname='public' AND tablename=item.table_name AND policyname='tenant_isolation') THEN
     EXECUTE format('CREATE POLICY tenant_isolation ON %I USING (tenant_id = nullif(current_setting(''app.tenant_id'',true),'''')) WITH CHECK (tenant_id = nullif(current_setting(''app.tenant_id'',true),''''))',item.table_name);
   END IF;
 END LOOP;
END $$;
-- The operator provisions login credentials separately. This role owns no data.
DO $$ BEGIN
 IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname='thr_runtime') THEN
   CREATE ROLE thr_runtime NOLOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOBYPASSRLS;
 END IF;
END $$;
GRANT USAGE ON SCHEMA public TO thr_runtime;
DO $$ DECLARE item RECORD; BEGIN
 FOR item IN SELECT tablename FROM pg_tables WHERE schemaname='public' AND tablename LIKE 'rag_%'
   AND tablename <> 'rag_schema_migrations'
 LOOP
   EXECUTE format('GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE %I TO thr_runtime',item.tablename);
 END LOOP;
END $$;


-- Enforce tenant references for new writes without rewriting legacy rows.
-- NOT VALID preserves old records for explicit integrity review; new writes are checked.
DO $$ BEGIN IF NOT EXISTS(SELECT 1 FROM pg_constraint WHERE conname='rag_parent_chunks_tenant_document_fk' AND conrelid='rag_parent_chunks'::regclass) THEN
 ALTER TABLE rag_parent_chunks ADD CONSTRAINT rag_parent_chunks_tenant_document_fk FOREIGN KEY(tenant_id,document_id) REFERENCES rag_documents(tenant_id,id) NOT VALID;
END IF; END $$;
DO $$ BEGIN IF NOT EXISTS(SELECT 1 FROM pg_constraint WHERE conname='rag_child_chunks_tenant_parent_fk' AND conrelid='rag_child_chunks'::regclass) THEN
 ALTER TABLE rag_child_chunks ADD CONSTRAINT rag_child_chunks_tenant_parent_fk FOREIGN KEY(tenant_id,document_id,parent_id) REFERENCES rag_parent_chunks(tenant_id,document_id,id) NOT VALID;
END IF; END $$;
DO $$ BEGIN IF NOT EXISTS(SELECT 1 FROM pg_constraint WHERE conname='rag_entities_tenant_document_fk' AND conrelid='rag_entities'::regclass) THEN
 ALTER TABLE rag_entities ADD CONSTRAINT rag_entities_tenant_document_fk FOREIGN KEY(tenant_id,document_id) REFERENCES rag_documents(tenant_id,id) NOT VALID;
END IF; END $$;
DO $$ BEGIN IF NOT EXISTS(SELECT 1 FROM pg_constraint WHERE conname='rag_relations_tenant_document_fk' AND conrelid='rag_relations'::regclass) THEN
 ALTER TABLE rag_relations ADD CONSTRAINT rag_relations_tenant_document_fk FOREIGN KEY(tenant_id,document_id) REFERENCES rag_documents(tenant_id,id) NOT VALID;
END IF; END $$;
DO $$ BEGIN IF NOT EXISTS(SELECT 1 FROM pg_constraint WHERE conname='rag_relations_tenant_subject_fk' AND conrelid='rag_relations'::regclass) THEN
 ALTER TABLE rag_relations ADD CONSTRAINT rag_relations_tenant_subject_fk FOREIGN KEY(tenant_id,subject_entity_id) REFERENCES rag_entities(tenant_id,id) NOT VALID;
END IF; END $$;
DO $$ BEGIN IF NOT EXISTS(SELECT 1 FROM pg_constraint WHERE conname='rag_relations_tenant_object_fk' AND conrelid='rag_relations'::regclass) THEN
 ALTER TABLE rag_relations ADD CONSTRAINT rag_relations_tenant_object_fk FOREIGN KEY(tenant_id,object_entity_id) REFERENCES rag_entities(tenant_id,id) NOT VALID;
END IF; END $$;
DO $$ BEGIN IF NOT EXISTS(SELECT 1 FROM pg_constraint WHERE conname='rag_entity_mentions_tenant_entity_fk' AND conrelid='rag_entity_mentions'::regclass) THEN
 ALTER TABLE rag_entity_mentions ADD CONSTRAINT rag_entity_mentions_tenant_entity_fk FOREIGN KEY(tenant_id,entity_id) REFERENCES rag_entities(tenant_id,id) NOT VALID;
END IF; END $$;
DO $$ BEGIN IF NOT EXISTS(SELECT 1 FROM pg_constraint WHERE conname='rag_entity_mentions_tenant_document_fk' AND conrelid='rag_entity_mentions'::regclass) THEN
 ALTER TABLE rag_entity_mentions ADD CONSTRAINT rag_entity_mentions_tenant_document_fk FOREIGN KEY(tenant_id,document_id) REFERENCES rag_documents(tenant_id,id) NOT VALID;
END IF; END $$;
DO $$ BEGIN IF NOT EXISTS(SELECT 1 FROM pg_constraint WHERE conname='rag_evidence_links_tenant_document_fk' AND conrelid='rag_evidence_links'::regclass) THEN
 ALTER TABLE rag_evidence_links ADD CONSTRAINT rag_evidence_links_tenant_document_fk FOREIGN KEY(tenant_id,document_id) REFERENCES rag_documents(tenant_id,id) NOT VALID;
END IF; END $$;
DO $$ BEGIN IF NOT EXISTS(SELECT 1 FROM pg_constraint WHERE conname='rag_evidence_links_tenant_chunk_fk' AND conrelid='rag_evidence_links'::regclass) THEN
 ALTER TABLE rag_evidence_links ADD CONSTRAINT rag_evidence_links_tenant_chunk_fk FOREIGN KEY(tenant_id,chunk_id) REFERENCES rag_child_chunks(tenant_id,id) NOT VALID;
END IF; END $$;
DO $$ BEGIN IF NOT EXISTS(SELECT 1 FROM pg_constraint WHERE conname='rag_candidate_facts_tenant_document_fk' AND conrelid='rag_candidate_facts'::regclass) THEN
 ALTER TABLE rag_candidate_facts ADD CONSTRAINT rag_candidate_facts_tenant_document_fk FOREIGN KEY(tenant_id,document_id) REFERENCES rag_documents(tenant_id,id) NOT VALID;
END IF; END $$;
DO $$ BEGIN IF NOT EXISTS(SELECT 1 FROM pg_constraint WHERE conname='rag_candidate_facts_tenant_chunk_fk' AND conrelid='rag_candidate_facts'::regclass) THEN
 ALTER TABLE rag_candidate_facts ADD CONSTRAINT rag_candidate_facts_tenant_chunk_fk FOREIGN KEY(tenant_id,chunk_id) REFERENCES rag_child_chunks(tenant_id,id) NOT VALID;
END IF; END $$;
DO $$ BEGIN IF NOT EXISTS(SELECT 1 FROM pg_constraint WHERE conname='rag_claims_tenant_document_fk' AND conrelid='rag_claims'::regclass) THEN
 ALTER TABLE rag_claims ADD CONSTRAINT rag_claims_tenant_document_fk FOREIGN KEY(tenant_id,source_document_id) REFERENCES rag_documents(tenant_id,id) NOT VALID;
END IF; END $$;
DO $$ BEGIN IF NOT EXISTS(SELECT 1 FROM pg_constraint WHERE conname='rag_claims_tenant_chunk_fk' AND conrelid='rag_claims'::regclass) THEN
 ALTER TABLE rag_claims ADD CONSTRAINT rag_claims_tenant_chunk_fk FOREIGN KEY(tenant_id,source_chunk_id) REFERENCES rag_child_chunks(tenant_id,id) NOT VALID;
END IF; END $$;
DO $$ BEGIN IF NOT EXISTS(SELECT 1 FROM pg_constraint WHERE conname='rag_claim_links_tenant_claim_fk' AND conrelid='rag_claim_links'::regclass) THEN
 ALTER TABLE rag_claim_links ADD CONSTRAINT rag_claim_links_tenant_claim_fk FOREIGN KEY(tenant_id,claim_id) REFERENCES rag_claims(tenant_id,id) NOT VALID;
END IF; END $$;
DO $$ BEGIN IF NOT EXISTS(SELECT 1 FROM pg_constraint WHERE conname='rag_claim_links_tenant_evidence_fk' AND conrelid='rag_claim_links'::regclass) THEN
 ALTER TABLE rag_claim_links ADD CONSTRAINT rag_claim_links_tenant_evidence_fk FOREIGN KEY(tenant_id,evidence_id) REFERENCES rag_evidence_links(tenant_id,id) NOT VALID;
END IF; END $$;
DO $$ BEGIN IF NOT EXISTS(SELECT 1 FROM pg_constraint WHERE conname='rag_answer_citations_tenant_evidence_fk' AND conrelid='rag_answer_citations'::regclass) THEN
 ALTER TABLE rag_answer_citations ADD CONSTRAINT rag_answer_citations_tenant_evidence_fk FOREIGN KEY(tenant_id,evidence_id) REFERENCES rag_evidence_links(tenant_id,id) NOT VALID;
END IF; END $$;
DO $$ BEGIN IF NOT EXISTS(SELECT 1 FROM pg_constraint WHERE conname='rag_claim_chains_tenant_source_fk' AND conrelid='rag_claim_chains'::regclass) THEN
 ALTER TABLE rag_claim_chains ADD CONSTRAINT rag_claim_chains_tenant_source_fk FOREIGN KEY(tenant_id,source_claim_id) REFERENCES rag_claims(tenant_id,claim_id) NOT VALID;
END IF; END $$;
DO $$ BEGIN IF NOT EXISTS(SELECT 1 FROM pg_constraint WHERE conname='rag_claim_chains_tenant_target_fk' AND conrelid='rag_claim_chains'::regclass) THEN
 ALTER TABLE rag_claim_chains ADD CONSTRAINT rag_claim_chains_tenant_target_fk FOREIGN KEY(tenant_id,target_claim_id) REFERENCES rag_claims(tenant_id,claim_id) NOT VALID;
END IF; END $$;
CREATE TABLE IF NOT EXISTS rag_corpus_revisions (
 tenant_id TEXT PRIMARY KEY, revision BIGINT NOT NULL DEFAULT 0,
 updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
ALTER TABLE rag_corpus_revisions ENABLE ROW LEVEL SECURITY;
ALTER TABLE rag_corpus_revisions FORCE ROW LEVEL SECURITY;
DO $$ BEGIN
 IF NOT EXISTS(SELECT 1 FROM pg_policies WHERE tablename='rag_corpus_revisions' AND policyname='tenant_isolation') THEN
  CREATE POLICY tenant_isolation ON rag_corpus_revisions
   USING (tenant_id=nullif(current_setting('app.tenant_id',true),''))
   WITH CHECK (tenant_id=nullif(current_setting('app.tenant_id',true),''));
 END IF;
END $$;
GRANT SELECT,INSERT,UPDATE,DELETE ON rag_corpus_revisions TO thr_runtime;
CREATE OR REPLACE FUNCTION rag_bump_corpus_revision() RETURNS TRIGGER AS $$
BEGIN
 INSERT INTO rag_corpus_revisions(tenant_id,revision) VALUES(COALESCE(NEW.tenant_id,OLD.tenant_id),1)
 ON CONFLICT(tenant_id) DO UPDATE SET revision=rag_corpus_revisions.revision+1,updated_at=now();
 RETURN COALESCE(NEW,OLD);
END; $$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS corpus_revision_changed ON rag_documents;
CREATE TRIGGER corpus_revision_changed AFTER INSERT OR UPDATE OR DELETE ON rag_documents
 FOR EACH ROW EXECUTE FUNCTION rag_bump_corpus_revision();
DROP TRIGGER IF EXISTS corpus_revision_changed ON rag_document_collections;
CREATE TRIGGER corpus_revision_changed AFTER INSERT OR UPDATE OR DELETE ON rag_document_collections
 FOR EACH ROW EXECUTE FUNCTION rag_bump_corpus_revision();
DROP TRIGGER IF EXISTS corpus_revision_changed ON rag_chunk_occurrences;
CREATE TRIGGER corpus_revision_changed AFTER INSERT OR UPDATE OR DELETE ON rag_chunk_occurrences
 FOR EACH ROW EXECUTE FUNCTION rag_bump_corpus_revision();
DROP TRIGGER IF EXISTS corpus_revision_changed ON rag_child_chunks;
CREATE TRIGGER corpus_revision_changed AFTER INSERT OR UPDATE OR DELETE ON rag_child_chunks
 FOR EACH ROW EXECUTE FUNCTION rag_bump_corpus_revision();
DROP TRIGGER IF EXISTS corpus_revision_changed ON rag_embedding_artifacts;
CREATE TRIGGER corpus_revision_changed AFTER INSERT OR UPDATE OR DELETE ON rag_embedding_artifacts
 FOR EACH ROW EXECUTE FUNCTION rag_bump_corpus_revision();
DROP TRIGGER IF EXISTS corpus_revision_changed ON rag_relations;
CREATE TRIGGER corpus_revision_changed AFTER INSERT OR UPDATE OR DELETE ON rag_relations
 FOR EACH ROW EXECUTE FUNCTION rag_bump_corpus_revision();


-- Additive occurrence readers. Existing public RPC signatures remain compatible.
CREATE OR REPLACE VIEW rag_retrieval_occurrences WITH (security_invoker=true) AS
 SELECT c.id AS child_id,o.tenant_id,o.id AS occurrence_id,o.parent_id,o.document_id,
        c.text,o.page,c.modality,c.embedding_1024,c.image_embedding_1024,
        o.index_in_document,o.index_in_parent,o.start_char_offset,o.end_char_offset,o.metadata
 FROM rag_child_chunks c JOIN rag_chunk_occurrences o ON o.tenant_id=c.tenant_id AND o.chunk_id=c.id
 UNION ALL
 SELECT c.id,c.tenant_id,NULL::uuid,c.parent_id,c.document_id,c.text,c.page,c.modality,
        c.embedding_1024,c.image_embedding_1024,c.index_in_parent,c.index_in_parent,
        c.start_char_offset,c.end_char_offset,c.metadata
 FROM rag_child_chunks c
 WHERE NOT EXISTS(SELECT 1 FROM rag_chunk_occurrences o
                  WHERE o.tenant_id=c.tenant_id AND o.chunk_id=c.id AND o.document_id=c.document_id);
GRANT SELECT ON rag_retrieval_occurrences TO thr_runtime;
CREATE OR REPLACE FUNCTION rag_lexical_search_occurrences(
 p_tenant_id TEXT,p_query TEXT,p_limit INT DEFAULT 50,p_collection TEXT DEFAULT NULL
) RETURNS TABLE(child_id UUID,parent_id UUID,document_id UUID,text TEXT,page INT,modality TEXT,rank REAL,occurrence_id UUID)
LANGUAGE SQL STABLE AS $$
 SELECT c.child_id,c.parent_id,c.document_id,c.text,c.page,c.modality,
        ts_rank_cd(to_tsvector('english',c.text),plainto_tsquery('english',p_query)) AS rank,c.occurrence_id
 FROM rag_retrieval_occurrences c
 WHERE c.tenant_id=p_tenant_id
 AND (p_collection IS NULL OR EXISTS(SELECT 1 FROM rag_document_collections d
      WHERE d.tenant_id=c.tenant_id AND d.document_id=c.document_id AND d.collection=p_collection))
 AND to_tsvector('english',c.text) @@ plainto_tsquery('english',p_query)
 ORDER BY rank DESC,c.document_id,c.index_in_document,c.child_id LIMIT p_limit;
$$;
CREATE OR REPLACE FUNCTION rag_semantic_search_occurrences(
 p_tenant_id TEXT,p_embedding VECTOR(1024),p_limit INT DEFAULT 100,p_collection TEXT DEFAULT NULL
) RETURNS TABLE(child_id UUID,parent_id UUID,document_id UUID,text TEXT,page INT,modality TEXT,similarity REAL,occurrence_id UUID)
LANGUAGE SQL STABLE AS $$
 SELECT c.child_id,c.parent_id,c.document_id,c.text,c.page,c.modality,
        (1-(c.embedding_1024 <=> p_embedding))::REAL,c.occurrence_id
 FROM rag_retrieval_occurrences c
 WHERE c.tenant_id=p_tenant_id AND c.embedding_1024 IS NOT NULL
 AND (p_collection IS NULL OR EXISTS(SELECT 1 FROM rag_document_collections d
      WHERE d.tenant_id=c.tenant_id AND d.document_id=c.document_id AND d.collection=p_collection))
 ORDER BY c.embedding_1024 <=> p_embedding,c.document_id,c.index_in_document,c.child_id LIMIT p_limit;
$$;


ALTER TABLE rag_candidate_facts ADD COLUMN IF NOT EXISTS owner_id TEXT;
ALTER TABLE rag_candidate_facts ADD COLUMN IF NOT EXISTS fact_text TEXT;
ALTER TABLE rag_candidate_facts ADD COLUMN IF NOT EXISTS evidence_ids TEXT[] NOT NULL DEFAULT '{}';
ALTER TABLE rag_answer_citations ADD COLUMN IF NOT EXISTS document_id UUID;
ALTER TABLE rag_answer_citations ADD COLUMN IF NOT EXISTS chunk_id UUID;
ALTER TABLE rag_answer_citations ADD COLUMN IF NOT EXISTS label TEXT;
ALTER TABLE rag_answer_citations ADD COLUMN IF NOT EXISTS trace_id TEXT;
ALTER TABLE rag_answer_citations ADD COLUMN IF NOT EXISTS evidence_ids TEXT[] NOT NULL DEFAULT '{}';
CREATE TABLE IF NOT EXISTS rag_code_files (
 file_id TEXT NOT NULL,tenant_id TEXT NOT NULL,repository_id TEXT NOT NULL,source_uri TEXT,
 relative_path TEXT NOT NULL,language TEXT,parse_status TEXT,content_hash TEXT,size_bytes BIGINT,
 metadata JSONB NOT NULL DEFAULT '{}',created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
 updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),PRIMARY KEY(tenant_id,file_id)
);
CREATE TABLE IF NOT EXISTS rag_code_modules (
 module_id TEXT NOT NULL,tenant_id TEXT NOT NULL,file_id TEXT NOT NULL,module_name TEXT,
 metadata JSONB NOT NULL DEFAULT '{}',PRIMARY KEY(tenant_id,module_id),
 FOREIGN KEY(tenant_id,file_id) REFERENCES rag_code_files(tenant_id,file_id)
);
CREATE TABLE IF NOT EXISTS rag_code_symbols (
 symbol_id TEXT NOT NULL,tenant_id TEXT NOT NULL,file_id TEXT NOT NULL,module_id TEXT,
 symbol_name TEXT,qualified_name TEXT,symbol_kind TEXT,start_line INT,end_line INT,
 metadata JSONB NOT NULL DEFAULT '{}',PRIMARY KEY(tenant_id,symbol_id),
 FOREIGN KEY(tenant_id,file_id) REFERENCES rag_code_files(tenant_id,file_id),
 FOREIGN KEY(tenant_id,module_id) REFERENCES rag_code_modules(tenant_id,module_id)
);
CREATE TABLE IF NOT EXISTS rag_code_edges (
 edge_id TEXT NOT NULL,tenant_id TEXT NOT NULL,repository_id TEXT NOT NULL,relation_type TEXT,
 source_node_type TEXT,source_node_id TEXT,target_node_type TEXT,target_node_id TEXT,
 confidence DOUBLE PRECISION,metadata JSONB NOT NULL DEFAULT '{}',PRIMARY KEY(tenant_id,edge_id)
);
DO $$ DECLARE item TEXT; BEGIN
 FOREACH item IN ARRAY ARRAY['rag_code_files','rag_code_modules','rag_code_symbols','rag_code_edges'] LOOP
  EXECUTE format('ALTER TABLE %I ENABLE ROW LEVEL SECURITY',item);
  EXECUTE format('ALTER TABLE %I FORCE ROW LEVEL SECURITY',item);
  IF NOT EXISTS(SELECT 1 FROM pg_policies WHERE tablename=item AND policyname='tenant_isolation') THEN
   EXECUTE format('CREATE POLICY tenant_isolation ON %I USING (tenant_id=nullif(current_setting(''app.tenant_id'',true),'''')) WITH CHECK(tenant_id=nullif(current_setting(''app.tenant_id'',true),''''))',item);
  END IF;
  EXECUTE format('GRANT SELECT,INSERT,UPDATE,DELETE ON %I TO thr_runtime',item);
 END LOOP;
END $$;


-- Session cookies are bearer credentials. Authentication can discover only the
-- session selected by a transaction-local token; content still uses tenant RLS.
DO $$ BEGIN
 IF NOT EXISTS(SELECT 1 FROM pg_policies WHERE tablename='rag_session_state' AND policyname='auth_session_lookup') THEN
  CREATE POLICY auth_session_lookup ON rag_session_state FOR SELECT
   USING (session_id=nullif(current_setting('app.auth_session_id',true),''));
 END IF;
END $$;


-- Preserve the audit table and UUID identity while exposing textual public IDs.
ALTER TABLE rag_audit_events
    ADD COLUMN IF NOT EXISTS event_id TEXT,
    ADD COLUMN IF NOT EXISTS action TEXT,
    ADD COLUMN IF NOT EXISTS resource_type TEXT,
    ADD COLUMN IF NOT EXISTS resource_id TEXT,
    ADD COLUMN IF NOT EXISTS outcome TEXT,
    ADD COLUMN IF NOT EXISTS metadata JSONB;

UPDATE rag_audit_events SET
    event_id = COALESCE(event_id, id::text),
    action = COALESCE(action, event_type),
    resource_type = COALESCE(resource_type, target_table),
    resource_id = COALESCE(resource_id, target_id::text),
    metadata = COALESCE(metadata, payload, '{}'::jsonb);

CREATE UNIQUE INDEX IF NOT EXISTS rag_audit_events_tenant_event_uidx
    ON rag_audit_events(tenant_id, event_id);

CREATE OR REPLACE FUNCTION rag_sync_audit_contract() RETURNS TRIGGER
LANGUAGE plpgsql AS $$
BEGIN
    NEW.event_id := COALESCE(NEW.event_id, NEW.id::text);
    NEW.action := COALESCE(NEW.action, NEW.event_type);
    NEW.event_type := COALESCE(NEW.event_type, NEW.action);
    NEW.resource_type := COALESCE(NEW.resource_type, NEW.target_table);
    NEW.target_table := COALESCE(NEW.target_table, NEW.resource_type);
    NEW.resource_id := COALESCE(NEW.resource_id, NEW.target_id::text);
    NEW.metadata := COALESCE(NEW.metadata, NEW.payload, '{}'::jsonb);
    NEW.payload := NEW.metadata;
    RETURN NEW;
END;
$$;
DROP TRIGGER IF EXISTS rag_audit_contract_insert ON rag_audit_events;
CREATE TRIGGER rag_audit_contract_insert BEFORE INSERT ON rag_audit_events
    FOR EACH ROW EXECUTE FUNCTION rag_sync_audit_contract();

ALTER TABLE rag_workflow_jobs ADD COLUMN IF NOT EXISTS idempotency_key TEXT;
-- Backfill only unambiguous historical keys; retain duplicate historical jobs.
WITH proven AS (
    SELECT tenant_id, workflow_name, metadata->>'idempotency_key' AS key
    FROM rag_workflow_jobs
    WHERE NULLIF(metadata->>'idempotency_key', '') IS NOT NULL
    GROUP BY tenant_id, workflow_name, metadata->>'idempotency_key'
    HAVING count(*) = 1
)
UPDATE rag_workflow_jobs AS jobs SET idempotency_key = proven.key
FROM proven
WHERE jobs.tenant_id = proven.tenant_id
  AND jobs.workflow_name = proven.workflow_name
  AND jobs.metadata->>'idempotency_key' = proven.key
  AND jobs.idempotency_key IS NULL;

CREATE UNIQUE INDEX IF NOT EXISTS rag_workflow_jobs_tenant_workflow_key_uidx
    ON rag_workflow_jobs(tenant_id, workflow_name, idempotency_key)
    WHERE idempotency_key IS NOT NULL;


ALTER TABLE rag_workflow_jobs
    ADD COLUMN IF NOT EXISTS lease_owner TEXT,
    ADD COLUMN IF NOT EXISTS lease_expires_at TIMESTAMPTZ,
    ADD COLUMN IF NOT EXISTS last_heartbeat_at TIMESTAMPTZ,
    ADD COLUMN IF NOT EXISTS checkpoint_version INTEGER NOT NULL DEFAULT 0;
CREATE INDEX IF NOT EXISTS rag_workflow_jobs_lease_idx
    ON rag_workflow_jobs(tenant_id, workflow_name, status, lease_expires_at);

CREATE TABLE IF NOT EXISTS rag_analytics_runs (
    tenant_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    function_name TEXT NOT NULL,
    function_version TEXT NOT NULL,
    input_payload JSONB NOT NULL DEFAULT '{}',
    result_payload JSONB NOT NULL DEFAULT '{}',
    status TEXT NOT NULL,
    error TEXT,
    metadata JSONB NOT NULL DEFAULT '{}',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    completed_at TIMESTAMPTZ,
    PRIMARY KEY (tenant_id, run_id)
);
CREATE INDEX IF NOT EXISTS rag_analytics_runs_lookup_idx
    ON rag_analytics_runs(tenant_id, function_name, created_at DESC);
ALTER TABLE rag_analytics_runs ENABLE ROW LEVEL SECURITY;
ALTER TABLE rag_analytics_runs FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS tenant_isolation ON rag_analytics_runs;
CREATE POLICY tenant_isolation ON rag_analytics_runs
    USING(tenant_id = NULLIF(current_setting('app.tenant_id', true), ''))
    WITH CHECK(tenant_id = NULLIF(current_setting('app.tenant_id', true), ''));
GRANT SELECT, INSERT, UPDATE, DELETE ON rag_analytics_runs TO thr_runtime;


-- Native schema implementing the langgraph-checkpoint-postgres 3.1.2 storage
-- contract. SDK setup() is never run by application processes. Tenant identity
-- is supplied by trusted transaction context; SDK thread keys include the tenant.
CREATE SCHEMA IF NOT EXISTS thr_langgraph;
CREATE TABLE IF NOT EXISTS thr_langgraph.checkpoint_migrations (v INTEGER PRIMARY KEY);
CREATE TABLE IF NOT EXISTS thr_langgraph.checkpoints (
    tenant_id TEXT NOT NULL DEFAULT NULLIF(current_setting('app.tenant_id', true), ''),
    thread_id TEXT NOT NULL,
    checkpoint_ns TEXT NOT NULL DEFAULT '',
    checkpoint_id TEXT NOT NULL,
    parent_checkpoint_id TEXT,
    type TEXT,
    checkpoint JSONB NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}',
    PRIMARY KEY(thread_id, checkpoint_ns, checkpoint_id)
);
CREATE TABLE IF NOT EXISTS thr_langgraph.checkpoint_blobs (
    tenant_id TEXT NOT NULL DEFAULT NULLIF(current_setting('app.tenant_id', true), ''),
    thread_id TEXT NOT NULL,
    checkpoint_ns TEXT NOT NULL DEFAULT '',
    channel TEXT NOT NULL,
    version TEXT NOT NULL,
    type TEXT NOT NULL,
    blob BYTEA,
    PRIMARY KEY(thread_id, checkpoint_ns, channel, version)
);
CREATE TABLE IF NOT EXISTS thr_langgraph.checkpoint_writes (
    tenant_id TEXT NOT NULL DEFAULT NULLIF(current_setting('app.tenant_id', true), ''),
    thread_id TEXT NOT NULL,
    checkpoint_ns TEXT NOT NULL DEFAULT '',
    checkpoint_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    idx INTEGER NOT NULL,
    channel TEXT NOT NULL,
    type TEXT,
    blob BYTEA NOT NULL,
    task_path TEXT NOT NULL DEFAULT '',
    PRIMARY KEY(thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
);
CREATE INDEX IF NOT EXISTS checkpoints_thread_id_idx ON thr_langgraph.checkpoints(thread_id);
CREATE INDEX IF NOT EXISTS checkpoint_blobs_thread_id_idx ON thr_langgraph.checkpoint_blobs(thread_id);
CREATE INDEX IF NOT EXISTS checkpoint_writes_thread_id_idx ON thr_langgraph.checkpoint_writes(thread_id);
INSERT INTO thr_langgraph.checkpoint_migrations(v)
    SELECT generate_series(0, 9) ON CONFLICT DO NOTHING;
GRANT USAGE ON SCHEMA thr_langgraph TO thr_runtime;
GRANT SELECT ON thr_langgraph.checkpoint_migrations TO thr_runtime;
DO $$
DECLARE table_name TEXT;
BEGIN
    FOREACH table_name IN ARRAY ARRAY['checkpoints','checkpoint_blobs','checkpoint_writes'] LOOP
        EXECUTE format('ALTER TABLE thr_langgraph.%I ENABLE ROW LEVEL SECURITY', table_name);
        EXECUTE format('ALTER TABLE thr_langgraph.%I FORCE ROW LEVEL SECURITY', table_name);
        EXECUTE format('DROP POLICY IF EXISTS tenant_isolation ON thr_langgraph.%I', table_name);
        EXECUTE format('CREATE POLICY tenant_isolation ON thr_langgraph.%I USING (tenant_id = NULLIF(current_setting(''app.tenant_id'', true), '''')) WITH CHECK (tenant_id = NULLIF(current_setting(''app.tenant_id'', true), ''''))', table_name);
        EXECUTE format('GRANT SELECT, INSERT, UPDATE, DELETE ON thr_langgraph.%I TO thr_runtime', table_name);
    END LOOP;
END $$;


-- Identity mutations use a separately provisioned server-side credential.
-- Content credentials retain read access for login and membership discovery.
REVOKE INSERT, UPDATE, DELETE, TRUNCATE, REFERENCES, TRIGGER
    ON rag_users, rag_tenants, rag_user_tenant_memberships FROM thr_runtime;
DO $$ BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname='thr_identity_admin') THEN
        CREATE ROLE thr_identity_admin NOLOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOBYPASSRLS;
    END IF;
END $$;
GRANT USAGE ON SCHEMA public TO thr_identity_admin;
GRANT SELECT, INSERT, UPDATE, DELETE
    ON rag_users, rag_tenants, rag_user_tenant_memberships TO thr_identity_admin;

-- V012: persisted retrieval source metadata
-- Append persisted provenance to occurrence readers without changing existing RPC signatures.
-- Existing columns retain their names/order so dependent views and old clients keep working.
CREATE OR REPLACE VIEW rag_retrieval_occurrences WITH (security_invoker=true) AS
WITH positions AS (
    SELECT c.id AS child_id, o.tenant_id, o.id AS occurrence_id, o.parent_id, o.document_id,
           c.text, o.page, c.modality, c.embedding_1024, c.image_embedding_1024,
           o.index_in_document, o.index_in_parent, o.start_char_offset, o.end_char_offset, o.metadata
    FROM rag_child_chunks c
    JOIN rag_chunk_occurrences o ON o.tenant_id=c.tenant_id AND o.chunk_id=c.id
    JOIN rag_documents d ON d.tenant_id=o.tenant_id AND d.id=o.document_id
    WHERE COALESCE(d.metadata #>> '{obsidian,stale}', 'false') != 'true'
    UNION ALL
    SELECT c.id, c.tenant_id, NULL::uuid, c.parent_id, c.document_id, c.text, c.page, c.modality,
           c.embedding_1024, c.image_embedding_1024, c.index_in_parent, c.index_in_parent,
           c.start_char_offset, c.end_char_offset, c.metadata
    FROM rag_child_chunks c
    JOIN rag_documents d ON d.tenant_id=c.tenant_id AND d.id=c.document_id
    WHERE COALESCE(d.metadata #>> '{obsidian,stale}', 'false') != 'true'
      AND NOT EXISTS (
        SELECT 1 FROM rag_chunk_occurrences o
        WHERE o.tenant_id=c.tenant_id AND o.chunk_id=c.id AND o.document_id=c.document_id
    )
)
SELECT p.*,
       COALESCE(NULLIF(p.metadata->>'source_uri', ''), s.canonical_source,
                d.canonical_source, d.file_path) AS source_uri,
       c.content_hash,
       COALESCE(s.file_name, d.file_name) AS file_name,
       d.title,
       COALESCE(p.page, parent.page_start) AS page_start,
       COALESCE(p.page, parent.page_end) AS page_end,
       p.start_char_offset AS char_start,
       p.end_char_offset AS char_end,
       ARRAY(
           SELECT ds.canonical_source FROM rag_document_sources ds
           WHERE ds.tenant_id=p.tenant_id AND ds.document_id=p.document_id
           ORDER BY ds.source_id
       ) AS source_uris
FROM positions p
JOIN rag_child_chunks c ON c.tenant_id=p.tenant_id AND c.id=p.child_id
JOIN rag_documents d ON d.tenant_id=p.tenant_id AND d.id=p.document_id
LEFT JOIN rag_parent_chunks parent ON parent.tenant_id=p.tenant_id AND parent.id=p.parent_id
LEFT JOIN rag_document_sources s
    ON s.tenant_id=p.tenant_id AND s.document_id=p.document_id
   AND s.source_id=p.metadata->>'source_id';

GRANT SELECT ON rag_retrieval_occurrences TO thr_runtime;

-- V013: durable rate-limit buckets
-- Durable tenant-scoped API rate-limit buckets.
CREATE TABLE IF NOT EXISTS rag_rate_limit_buckets (
    tenant_id TEXT NOT NULL REFERENCES rag_tenants(id) ON DELETE CASCADE,
    bucket_id TEXT NOT NULL,
    subject_id TEXT NOT NULL DEFAULT 'anonymous',
    session_id TEXT,
    endpoint TEXT,
    action TEXT NOT NULL DEFAULT 'request',
    provider TEXT,
    ip_hash TEXT,
    metric TEXT NOT NULL CHECK (metric IN ('requests', 'tokens')),
    window_start TIMESTAMPTZ NOT NULL,
    window_seconds INTEGER NOT NULL CHECK (window_seconds > 0),
    limit_value INTEGER NOT NULL CHECK (limit_value >= 0),
    used INTEGER NOT NULL DEFAULT 0 CHECK (used >= 0),
    metadata JSONB NOT NULL DEFAULT '{}'::JSONB,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, bucket_id)
);

CREATE INDEX IF NOT EXISTS rag_rate_limit_buckets_scope_idx
    ON rag_rate_limit_buckets (tenant_id, subject_id, endpoint, action, provider, window_start DESC);

CREATE INDEX IF NOT EXISTS rag_rate_limit_buckets_expiry_idx
    ON rag_rate_limit_buckets (window_start, window_seconds);

ALTER TABLE rag_rate_limit_buckets ENABLE ROW LEVEL SECURITY;
ALTER TABLE rag_rate_limit_buckets FORCE ROW LEVEL SECURITY;
DO $$ BEGIN
 IF NOT EXISTS(SELECT 1 FROM pg_policies WHERE schemaname='public' AND tablename='rag_rate_limit_buckets' AND policyname='tenant_isolation') THEN
   CREATE POLICY tenant_isolation ON rag_rate_limit_buckets USING (tenant_id = nullif(current_setting('app.tenant_id',true),'')) WITH CHECK (tenant_id = nullif(current_setting('app.tenant_id',true),''));
 END IF;
END $$;
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE rag_rate_limit_buckets TO thr_runtime;

-- Recoverable graph mutations. Apply explicitly; never from application startup.
CREATE TABLE IF NOT EXISTS graph_write_queue (
    tenant_id TEXT NOT NULL REFERENCES rag_tenants(id) ON DELETE CASCADE,
    operation_id TEXT NOT NULL CHECK (length(btrim(operation_id)) > 0),
    sequence_id BIGINT GENERATED ALWAYS AS IDENTITY UNIQUE,
    topic_id TEXT NOT NULL CHECK (length(btrim(topic_id)) > 0),
    entity_id TEXT NOT NULL CHECK (length(btrim(entity_id)) > 0),
    scope_key TEXT NOT NULL,
    operation_type TEXT NOT NULL CHECK (length(btrim(operation_type)) > 0),
    payload JSONB NOT NULL DEFAULT '{}'::jsonb CHECK (jsonb_typeof(payload) = 'object'),
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb CHECK (jsonb_typeof(metadata) = 'object'),
    payload_hash TEXT NOT NULL CHECK (payload_hash ~ '^[a-f0-9]{64}$'),
    status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'running', 'completed', 'failed')),
    attempts INTEGER NOT NULL DEFAULT 0 CHECK (attempts >= 0),
    owner_id TEXT,
    fencing_version BIGINT NOT NULL DEFAULT 0 CHECK (fencing_version >= 0),
    lease_expires_at TIMESTAMPTZ,
    result JSONB,
    error TEXT,
    started_at TIMESTAMPTZ,
    completed_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, operation_id),
    CHECK (status <> 'running' OR (owner_id IS NOT NULL AND lease_expires_at IS NOT NULL)),
    CHECK (status <> 'completed' OR completed_at IS NOT NULL)
);

CREATE INDEX IF NOT EXISTS graph_write_queue_claim_idx
    ON graph_write_queue (tenant_id, sequence_id) WHERE status IN ('pending', 'running');
CREATE INDEX IF NOT EXISTS graph_write_queue_scope_idx
    ON graph_write_queue (tenant_id, scope_key, sequence_id) WHERE status IN ('pending', 'running', 'failed');
CREATE INDEX IF NOT EXISTS graph_write_queue_status_idx
    ON graph_write_queue (tenant_id, updated_at DESC, sequence_id DESC);

ALTER TABLE graph_write_queue ENABLE ROW LEVEL SECURITY;
ALTER TABLE graph_write_queue FORCE ROW LEVEL SECURITY;
DO $$ BEGIN
 IF NOT EXISTS (SELECT 1 FROM pg_policies WHERE schemaname='public' AND tablename='graph_write_queue' AND policyname='tenant_isolation') THEN
   CREATE POLICY tenant_isolation ON graph_write_queue
      USING (tenant_id = nullif(current_setting('app.tenant_id',true),''))
      WITH CHECK (tenant_id = nullif(current_setting('app.tenant_id',true),''));
 END IF;
END $$;
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE graph_write_queue TO thr_runtime;
GRANT USAGE, SELECT ON SEQUENCE graph_write_queue_sequence_id_seq TO thr_runtime;
-- Runtime gates verify the immutable schema history without migration privileges.
-- The fresh baseline records its history after this migration's schema block.
DO $$ BEGIN
 IF to_regclass('public.rag_schema_migrations') IS NOT NULL THEN
   GRANT SELECT ON TABLE rag_schema_migrations TO thr_runtime;
 END IF;
END $$;

-- Add dimension-agnostic artifact vectors for strict embedding identity retrieval.
-- This intentionally avoids ANN indexes because pgvector ANN operator classes have
-- dimension limits that are independent from the vector storage type.

ALTER TABLE rag_embedding_artifacts
  ADD COLUMN IF NOT EXISTS embedding_vector VECTOR;

DO $$
BEGIN
  ALTER TABLE rag_embedding_artifacts
    ADD CONSTRAINT rag_embedding_artifacts_embedding_vector_dim_ck
    CHECK (embedding_vector IS NULL OR vector_dims(embedding_vector) = dimensions);
EXCEPTION
  WHEN duplicate_object THEN NULL;
END $$;

CREATE INDEX IF NOT EXISTS rag_embedding_artifacts_identity_vector_idx
  ON rag_embedding_artifacts (
    tenant_id,
    provider,
    model_id,
    model_revision,
    dimensions,
    modality,
    content_hash
  )
  WHERE embedding_vector IS NOT NULL;

DROP TRIGGER IF EXISTS corpus_revision_changed ON rag_embedding_artifacts;
CREATE TRIGGER corpus_revision_changed
  AFTER INSERT OR UPDATE OR DELETE ON rag_embedding_artifacts
  FOR EACH ROW EXECUTE FUNCTION rag_bump_corpus_revision();

-- Preserve legacy mention identities; attach occurrences only when unambiguous.
ALTER TABLE rag_entity_mentions ADD COLUMN IF NOT EXISTS occurrence_id UUID;
ALTER TABLE rag_entity_mentions ADD COLUMN IF NOT EXISTS extractor_id TEXT;
ALTER TABLE rag_entity_mentions ADD COLUMN IF NOT EXISTS extractor_version TEXT;
ALTER TABLE rag_entity_mentions ADD COLUMN IF NOT EXISTS model_id TEXT;
ALTER TABLE rag_entity_mentions ADD COLUMN IF NOT EXISTS model_revision TEXT;
ALTER TABLE rag_entity_mentions ADD COLUMN IF NOT EXISTS metadata JSONB NOT NULL DEFAULT '{}';

CREATE UNIQUE INDEX IF NOT EXISTS rag_chunk_occurrences_mention_identity_uq
 ON rag_chunk_occurrences(tenant_id,id,document_id,parent_id,chunk_id);

WITH proven AS (
 SELECT m.id, (array_agg(o.id))[1] AS occurrence_id
 FROM rag_entity_mentions m
 JOIN rag_chunk_occurrences o ON o.tenant_id=m.tenant_id
   AND o.document_id=m.document_id AND o.parent_id=m.parent_chunk_id
   AND o.chunk_id=m.child_chunk_id
 WHERE m.occurrence_id IS NULL
 GROUP BY m.id HAVING count(*)=1
)
UPDATE rag_entity_mentions m SET occurrence_id=p.occurrence_id
 FROM proven p WHERE m.id=p.id;

DO $$ BEGIN
 IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname='rag_entity_mentions_occurrence_fk'
                AND conrelid='rag_entity_mentions'::regclass) THEN
  ALTER TABLE rag_entity_mentions ADD CONSTRAINT rag_entity_mentions_occurrence_fk
   FOREIGN KEY(tenant_id,occurrence_id,document_id,parent_chunk_id,child_chunk_id)
   REFERENCES rag_chunk_occurrences(tenant_id,id,document_id,parent_id,chunk_id);
 END IF;
 IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname='rag_entity_mentions_occurrence_complete_ck'
                AND conrelid='rag_entity_mentions'::regclass) THEN
  ALTER TABLE rag_entity_mentions ADD CONSTRAINT rag_entity_mentions_occurrence_complete_ck
   CHECK(occurrence_id IS NULL OR
    (document_id IS NOT NULL AND parent_chunk_id IS NOT NULL AND child_chunk_id IS NOT NULL));
 END IF;
END $$;

CREATE INDEX IF NOT EXISTS rag_entity_mentions_occurrence_idx
 ON rag_entity_mentions(tenant_id,occurrence_id) WHERE occurrence_id IS NOT NULL;
ALTER TABLE rag_entity_mentions ENABLE ROW LEVEL SECURITY;
ALTER TABLE rag_entity_mentions FORCE ROW LEVEL SECURITY;

-- Baseline migration history (generated from immutable migration checksums).
CREATE TABLE IF NOT EXISTS rag_schema_migrations (
    version INTEGER PRIMARY KEY, name TEXT NOT NULL,
    checksum TEXT NOT NULL, applied_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    applied_by TEXT NOT NULL DEFAULT current_user
);
INSERT INTO rag_schema_migrations(version, name, checksum) VALUES
(1, 'V001__baseline.sql', '48596790d41f678fa16f4b4282c84b18466b551bc4cc835ad51ce2df14c23793'),
(2, 'V002__provenance_and_durable_state.sql', '4db2957472cf1a7b20ae779f7921ec3cd106a573441cf9941d451ddfc1acd39f'),
(3, 'V003__tenant_isolation.sql', '7d3ac15a7997181edd670795a1f32f30b0f7f0a3f612a808e11acc80896e0709'),
(4, 'V004__tenant_references_and_corpus_revisions.sql', '4764003cf1725d344bf7a035e511c6548dc82d8327408d0e861a44071d6a1a4e'),
(5, 'V005__occurrence_retrieval.sql', 'bfc749c4873cf516e6b0b4ae4b56b2e675dadf1681577e267efc938e5572323b'),
(6, 'V006__code_and_citation_contracts.sql', '4312131d466d3e0b2379ffea4f03246afab49e689855b16c08de1aec1353f62c'),
(7, 'V007__authentication_session_lookup.sql', '7bd5d714d92473dc92b4e0cf794fb6fd191c9b3907fd9aa20739f064cbaad89c'),
(8, 'V008__audit_and_workflow_idempotency.sql', '6e66b6aeedd9a47a1fcc218e2ce049dfe249430851dc28d091911937dccc6d9e'),
(9, 'V009__workflow_leases_and_analytics.sql', 'f5fd1c5551e1f3d7e5f33f8350b297abce604a51288920b4edf55786d76a112a'),
(10, 'V010__langgraph_checkpoints.sql', '1074d5c86a7f775c51fad05437d213c50ef2c592ff26e4fed005ae0478a246ce'),
(11, 'V011__identity_administration_role.sql', '6786c3fef89fd2e8dd4fa6d0e035d9d3af4e4317b6b330c3e7aaadc98efc9cca'),
(12, 'V012__retrieval_source_metadata.sql', '2c552c50409af3bc64c7b49c2c4df7c13b211e7bcfdeccfad4a4bbc5c1fa34ef'),
(13, 'V013__rate_limit_buckets.sql', '4620185a380471d6f0f6a05dfe7a017cf5ba1f1d5429b221c148140c9d4de035'),
(14, 'V014__graph_write_queue.sql', '35d51783141875abd01beadd234e61a355553440883ae9a8d0e31451fe2cd149'),
(15, 'V015__stale_document_retrieval_filter.sql', '22903d03172b7831542655a542241add69f995825ce50f279bad449ccb130445'),
(16, 'V016__timestamp_defaults_use_timestamptz.sql', '091bf14ac3b0c2067b214480852590f2b0e78c9ff174f12caba23fb5fb3783c1'),
(17, 'V017__embedding_artifact_vectors.sql', '99fd0545c6a9d529404edc03438d6b38b129eab1cd39b59df6c800689ad6a501'),
(18, 'V018__entity_mention_occurrences.sql', '4387673035213be4ae3aa783a353215d244b2e58fc8a7f4d43d003e3e1656b6b')
ON CONFLICT (version) DO NOTHING;
DO $$ BEGIN
 IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'thr_runtime') THEN
   GRANT SELECT ON TABLE rag_schema_migrations TO thr_runtime;
 END IF;
END $$;
