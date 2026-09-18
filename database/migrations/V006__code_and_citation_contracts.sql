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
