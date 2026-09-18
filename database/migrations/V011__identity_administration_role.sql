-- Identity mutations use a separately provisioned server-side credential.
-- Content credentials retain read access for login and membership discovery.
REVOKE INSERT, UPDATE, DELETE, TRUNCATE, REFERENCES, TRIGGER
    ON rag_users, rag_tenants, rag_user_tenant_memberships FROM thr_runtime;
DO $$ BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname='thr_identity_admin') THEN
        CREATE ROLE thr_identity_admin NOLOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOBYPASSRLS;
    END IF;
END $$;
GRANT USAGE ON SCHEMA public TO thr_identity_admin;
GRANT SELECT, INSERT, UPDATE, DELETE
    ON rag_users, rag_tenants, rag_user_tenant_memberships TO thr_identity_admin;
