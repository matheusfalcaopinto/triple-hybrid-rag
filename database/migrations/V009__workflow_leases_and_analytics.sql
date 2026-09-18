ALTER TABLE rag_workflow_jobs
    ADD COLUMN IF NOT EXISTS lease_owner TEXT,
    ADD COLUMN IF NOT EXISTS lease_expires_at TIMESTAMPTZ,
    ADD COLUMN IF NOT EXISTS last_heartbeat_at TIMESTAMPTZ,
    ADD COLUMN IF NOT EXISTS checkpoint_version INTEGER NOT NULL DEFAULT 0;
CREATE INDEX IF NOT EXISTS rag_workflow_jobs_lease_idx
    ON rag_workflow_jobs(tenant_id, workflow_name, status, lease_expires_at);

CREATE TABLE IF NOT EXISTS rag_analytics_runs (
    tenant_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    function_name TEXT NOT NULL,
    function_version TEXT NOT NULL,
    input_payload JSONB NOT NULL DEFAULT '{}',
    result_payload JSONB NOT NULL DEFAULT '{}',
    status TEXT NOT NULL,
    error TEXT,
    metadata JSONB NOT NULL DEFAULT '{}',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    completed_at TIMESTAMPTZ,
    PRIMARY KEY (tenant_id, run_id)
);
CREATE INDEX IF NOT EXISTS rag_analytics_runs_lookup_idx
    ON rag_analytics_runs(tenant_id, function_name, created_at DESC);
ALTER TABLE rag_analytics_runs ENABLE ROW LEVEL SECURITY;
ALTER TABLE rag_analytics_runs FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS tenant_isolation ON rag_analytics_runs;
CREATE POLICY tenant_isolation ON rag_analytics_runs
    USING(tenant_id = NULLIF(current_setting('app.tenant_id', true), ''))
    WITH CHECK(tenant_id = NULLIF(current_setting('app.tenant_id', true), ''));
GRANT SELECT, INSERT, UPDATE, DELETE ON rag_analytics_runs TO thr_runtime;
