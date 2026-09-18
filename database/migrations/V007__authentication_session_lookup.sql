-- Session cookies are bearer credentials. Authentication can discover only the
-- session selected by a transaction-local token; content still uses tenant RLS.
DO $$ BEGIN
 IF NOT EXISTS(SELECT 1 FROM pg_policies WHERE tablename='rag_session_state' AND policyname='auth_session_lookup') THEN
  CREATE POLICY auth_session_lookup ON rag_session_state FOR SELECT
   USING (session_id=nullif(current_setting('app.auth_session_id',true),''));
 END IF;
END $$;
