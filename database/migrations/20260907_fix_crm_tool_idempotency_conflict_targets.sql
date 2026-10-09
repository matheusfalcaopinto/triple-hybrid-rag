-- Make Supabase/PostgREST on_conflict=org_id,idempotency_key usable for CRM tools.
-- PostgreSQL cannot infer the historical partial unique indexes from
-- ON CONFLICT (org_id, idempotency_key) unless the conflict target also names
-- the partial-index predicate. A full nullable unique index still allows any
-- number of manual rows with a NULL idempotency_key because PostgreSQL treats
-- NULL values as distinct by default.

create unique index if not exists customer_facts_org_idempotency_key_full_unique
  on customer_facts(org_id, idempotency_key);

create unique index if not exists action_items_org_idempotency_key_full_unique
  on action_items(org_id, idempotency_key);
