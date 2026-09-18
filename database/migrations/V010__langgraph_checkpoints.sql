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
