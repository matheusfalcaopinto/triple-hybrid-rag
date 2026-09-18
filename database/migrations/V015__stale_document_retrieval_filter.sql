-- Exclude document-level stale Obsidian rows from live retrieval occurrence readers.
-- Historical direct citation lookups should use citation/evidence tables by id, not this live retrieval view.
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
