-- Make control-plane CRM create tools replay-safe at the Supabase boundary.
-- The partial indexes preserve existing rows and permit manual records without a key.

alter table customer_facts
  add column if not exists idempotency_key text;

create unique index if not exists customer_facts_org_idempotency_key_unique
  on customer_facts(org_id, idempotency_key)
  where idempotency_key is not null;

alter table action_items
  add column if not exists idempotency_key text;

create unique index if not exists action_items_org_idempotency_key_unique
  on action_items(org_id, idempotency_key)
  where idempotency_key is not null;
