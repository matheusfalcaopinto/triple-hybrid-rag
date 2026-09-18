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
    created_at TIMESTAMPTZ DEFAULT TIMEZONE('utc', NOW()) NOT NULL,
    updated_at TIMESTAMPTZ DEFAULT TIMEZONE('utc', NOW()) NOT NULL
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
    created_at TIMESTAMPTZ DEFAULT TIMEZONE('utc', NOW()) NOT NULL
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
    created_at TIMESTAMPTZ DEFAULT TIMEZONE('utc', NOW()) NOT NULL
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
    created_at TIMESTAMPTZ DEFAULT TIMEZONE('utc', NOW()) NOT NULL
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
    created_at TIMESTAMPTZ DEFAULT TIMEZONE('utc', NOW()) NOT NULL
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
    created_at TIMESTAMPTZ DEFAULT TIMEZONE('utc', NOW()) NOT NULL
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
    NEW.updated_at = TIMEZONE('utc', NOW());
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
    created_at TIMESTAMPTZ DEFAULT TIMEZONE('utc', NOW()) NOT NULL,
    updated_at TIMESTAMPTZ DEFAULT TIMEZONE('utc', NOW()) NOT NULL,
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
    created_at TIMESTAMPTZ DEFAULT TIMEZONE('utc', NOW()) NOT NULL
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
    created_at TIMESTAMPTZ DEFAULT TIMEZONE('utc', NOW()) NOT NULL,
    updated_at TIMESTAMPTZ DEFAULT TIMEZONE('utc', NOW()) NOT NULL,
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
    created_at TIMESTAMPTZ DEFAULT TIMEZONE('utc', NOW()) NOT NULL,
    updated_at TIMESTAMPTZ DEFAULT TIMEZONE('utc', NOW()) NOT NULL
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
    created_at TIMESTAMPTZ DEFAULT TIMEZONE('utc', NOW()) NOT NULL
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
    created_at TIMESTAMPTZ DEFAULT TIMEZONE('utc', NOW()) NOT NULL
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
    created_at TIMESTAMPTZ DEFAULT TIMEZONE('utc', NOW()) NOT NULL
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
    created_at TIMESTAMPTZ DEFAULT TIMEZONE('utc', NOW()) NOT NULL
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
    created_at TIMESTAMPTZ DEFAULT TIMEZONE('utc', NOW()) NOT NULL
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
