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
