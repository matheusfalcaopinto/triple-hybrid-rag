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
 modality TEXT NOT NULL, payload JSONB NOT NULL, created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
 PRIMARY KEY(tenant_id,embedding_id)
);
CREATE INDEX IF NOT EXISTS rag_embedding_artifacts_reuse_idx ON rag_embedding_artifacts
 (tenant_id,content_hash,provider,model_id,model_revision,dimensions,modality);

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

