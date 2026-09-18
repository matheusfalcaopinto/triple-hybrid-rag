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
