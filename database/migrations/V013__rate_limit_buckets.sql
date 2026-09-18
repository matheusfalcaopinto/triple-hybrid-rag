-- Durable tenant-scoped API rate-limit buckets.
CREATE TABLE IF NOT EXISTS rag_rate_limit_buckets (
    tenant_id TEXT NOT NULL REFERENCES rag_tenants(id) ON DELETE CASCADE,
    bucket_id TEXT NOT NULL,
    subject_id TEXT NOT NULL DEFAULT 'anonymous',
    session_id TEXT,
    endpoint TEXT,
    action TEXT NOT NULL DEFAULT 'request',
    provider TEXT,
    ip_hash TEXT,
    metric TEXT NOT NULL CHECK (metric IN ('requests', 'tokens')),
    window_start TIMESTAMPTZ NOT NULL,
    window_seconds INTEGER NOT NULL CHECK (window_seconds > 0),
    limit_value INTEGER NOT NULL CHECK (limit_value >= 0),
    used INTEGER NOT NULL DEFAULT 0 CHECK (used >= 0),
    metadata JSONB NOT NULL DEFAULT '{}'::JSONB,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, bucket_id)
);

CREATE INDEX IF NOT EXISTS rag_rate_limit_buckets_scope_idx
    ON rag_rate_limit_buckets (tenant_id, subject_id, endpoint, action, provider, window_start DESC);

CREATE INDEX IF NOT EXISTS rag_rate_limit_buckets_expiry_idx
    ON rag_rate_limit_buckets (window_start, window_seconds);

ALTER TABLE rag_rate_limit_buckets ENABLE ROW LEVEL SECURITY;
ALTER TABLE rag_rate_limit_buckets FORCE ROW LEVEL SECURITY;
DO $$ BEGIN
 IF NOT EXISTS(SELECT 1 FROM pg_policies WHERE schemaname='public' AND tablename='rag_rate_limit_buckets' AND policyname='tenant_isolation') THEN
   CREATE POLICY tenant_isolation ON rag_rate_limit_buckets USING (tenant_id = nullif(current_setting('app.tenant_id',true),'')) WITH CHECK (tenant_id = nullif(current_setting('app.tenant_id',true),''));
 END IF;
END $$;
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE rag_rate_limit_buckets TO thr_runtime;
