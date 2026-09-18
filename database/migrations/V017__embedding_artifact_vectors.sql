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
