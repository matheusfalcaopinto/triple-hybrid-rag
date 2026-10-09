# Membership uniqueness upgrade

Revision `3c4d5e6f7a8b` enforces one membership per `(establishment_id, user_id)`.
The new member add/role/remove endpoints serialize on the establishment row and
recheck administrator authority after locking. These protections do not repair
historical duplicates created before the constraint existed.

## Before an authorized rollout

Take and verify a recoverable database backup using the deployment's existing
procedure. On the intended database, run this read-only preflight:

```sql
SELECT establishment_id, user_id, COUNT(*) AS membership_rows
FROM establishment_users
GROUP BY establishment_id, user_id
HAVING COUNT(*) > 1;
```

Any returned row blocks upgrade. Review the duplicate roles and account/tenant
ownership with the responsible administrator; an explicit resolution policy is
required. Do not automatically delete duplicates, pick the most privileged role,
or treat IDs returned by the audit as authorization to mutate data. The migration
intentionally fails rather than discarding membership information.

Once the audit is empty, apply the normal Alembic upgrade in a maintenance window
appropriate for the database size, verify the revision and constraint, and rerun
membership list/add/role/removal checks using isolated test accounts. Test the same
upgrade against a representative restored snapshot before production.

## Recovery and boundaries

- A duplicate-data failure requires investigation, not repeated blind retries.
- Downgrading only this revision removes uniqueness enforcement; it does not
  restore deleted memberships or reverse role changes. Restore data from an
  approved backup if data recovery is needed.
- The last-admin rule counts admin membership rows, including inactive accounts.
  It does not guarantee an active administrator can sign in. Check operational
  administrator access separately.
- Adding an existing account grants access immediately. Unknown email addresses
  create pending records only; no email delivery or acceptance flow is implemented.
- This runbook is preparation, not evidence that a production database was audited,
  migrated, backed up or restored. No such external operations were performed here.
