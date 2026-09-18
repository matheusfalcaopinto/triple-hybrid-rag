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
