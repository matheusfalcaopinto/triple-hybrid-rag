-- Preserve the audit table and UUID identity while exposing textual public IDs.
ALTER TABLE rag_audit_events
    ADD COLUMN IF NOT EXISTS event_id TEXT,
    ADD COLUMN IF NOT EXISTS action TEXT,
    ADD COLUMN IF NOT EXISTS resource_type TEXT,
    ADD COLUMN IF NOT EXISTS resource_id TEXT,
    ADD COLUMN IF NOT EXISTS outcome TEXT,
    ADD COLUMN IF NOT EXISTS metadata JSONB;

UPDATE rag_audit_events SET
    event_id = COALESCE(event_id, id::text),
    action = COALESCE(action, event_type),
    resource_type = COALESCE(resource_type, target_table),
    resource_id = COALESCE(resource_id, target_id::text),
    metadata = COALESCE(metadata, payload, '{}'::jsonb);

CREATE UNIQUE INDEX IF NOT EXISTS rag_audit_events_tenant_event_uidx
    ON rag_audit_events(tenant_id, event_id);

CREATE OR REPLACE FUNCTION rag_sync_audit_contract() RETURNS TRIGGER
LANGUAGE plpgsql AS $$
BEGIN
    NEW.event_id := COALESCE(NEW.event_id, NEW.id::text);
    NEW.action := COALESCE(NEW.action, NEW.event_type);
    NEW.event_type := COALESCE(NEW.event_type, NEW.action);
    NEW.resource_type := COALESCE(NEW.resource_type, NEW.target_table);
    NEW.target_table := COALESCE(NEW.target_table, NEW.resource_type);
    NEW.resource_id := COALESCE(NEW.resource_id, NEW.target_id::text);
    NEW.metadata := COALESCE(NEW.metadata, NEW.payload, '{}'::jsonb);
    NEW.payload := NEW.metadata;
    RETURN NEW;
END;
$$;
DROP TRIGGER IF EXISTS rag_audit_contract_insert ON rag_audit_events;
CREATE TRIGGER rag_audit_contract_insert BEFORE INSERT ON rag_audit_events
    FOR EACH ROW EXECUTE FUNCTION rag_sync_audit_contract();

ALTER TABLE rag_workflow_jobs ADD COLUMN IF NOT EXISTS idempotency_key TEXT;
-- Backfill only unambiguous historical keys; retain duplicate historical jobs.
WITH proven AS (
    SELECT tenant_id, workflow_name, metadata->>'idempotency_key' AS key
    FROM rag_workflow_jobs
    WHERE NULLIF(metadata->>'idempotency_key', '') IS NOT NULL
    GROUP BY tenant_id, workflow_name, metadata->>'idempotency_key'
    HAVING count(*) = 1
)
UPDATE rag_workflow_jobs AS jobs SET idempotency_key = proven.key
FROM proven
WHERE jobs.tenant_id = proven.tenant_id
  AND jobs.workflow_name = proven.workflow_name
  AND jobs.metadata->>'idempotency_key' = proven.key
  AND jobs.idempotency_key IS NULL;

CREATE UNIQUE INDEX IF NOT EXISTS rag_workflow_jobs_tenant_workflow_key_uidx
    ON rag_workflow_jobs(tenant_id, workflow_name, idempotency_key)
    WHERE idempotency_key IS NOT NULL;
