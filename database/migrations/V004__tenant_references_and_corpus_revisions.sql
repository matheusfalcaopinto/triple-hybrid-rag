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
DROP TRIGGER IF EXISTS corpus_revision_changed ON rag_relations;
CREATE TRIGGER corpus_revision_changed AFTER INSERT OR UPDATE OR DELETE ON rag_relations
 FOR EACH ROW EXECUTE FUNCTION rag_bump_corpus_revision();
