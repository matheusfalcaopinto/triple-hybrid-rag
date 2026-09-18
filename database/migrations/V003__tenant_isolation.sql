-- Content and durable state fail closed without a transaction-local tenant.
-- Identity discovery is intentionally separate from content authorization.
DO $$
DECLARE item RECORD;
BEGIN
 FOR item IN SELECT c.table_name FROM information_schema.columns c
   WHERE c.table_schema='public' AND c.column_name='tenant_id'
   AND c.table_name NOT IN ('rag_user_tenant_memberships')
   AND EXISTS (SELECT 1 FROM pg_tables t WHERE t.schemaname='public' AND t.tablename=c.table_name)
 LOOP
   EXECUTE format('ALTER TABLE %I ENABLE ROW LEVEL SECURITY',item.table_name);
   EXECUTE format('ALTER TABLE %I FORCE ROW LEVEL SECURITY',item.table_name);
   IF NOT EXISTS(SELECT 1 FROM pg_policies WHERE schemaname='public' AND tablename=item.table_name AND policyname='tenant_isolation') THEN
     EXECUTE format('CREATE POLICY tenant_isolation ON %I USING (tenant_id = nullif(current_setting(''app.tenant_id'',true),'''')) WITH CHECK (tenant_id = nullif(current_setting(''app.tenant_id'',true),''''))',item.table_name);
   END IF;
 END LOOP;
END $$;
-- The operator provisions login credentials separately. This role owns no data.
DO $$ BEGIN
 IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname='thr_runtime') THEN
   CREATE ROLE thr_runtime NOLOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOBYPASSRLS;
 END IF;
END $$;
GRANT USAGE ON SCHEMA public TO thr_runtime;
DO $$ DECLARE item RECORD; BEGIN
 FOR item IN SELECT tablename FROM pg_tables WHERE schemaname='public' AND tablename LIKE 'rag_%'
   AND tablename <> 'rag_schema_migrations'
 LOOP
   EXECUTE format('GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE %I TO thr_runtime',item.tablename);
 END LOOP;
END $$;
