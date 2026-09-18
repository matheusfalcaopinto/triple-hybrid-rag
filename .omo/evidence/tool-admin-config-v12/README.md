# Admin config v12 proof

Prepared only. The runner defaults to `prepare` and makes no HTTP requests unless `THR_ADMIN_CONFIG_V12_PHASE=run` is set after backend READY.

Scope covered in `run` phase:

- login as the real ops admin fixture;
- create a dedicated synthetic tenant and refuse to mutate an existing tenant unless `THR_ADMIN_CONFIG_ALLOW_EXISTING_TENANT=1` is explicitly set;
- record the synthetic tenant's original `/api/config` audit count before writes and require it to be empty for a new tenant;
- verify `/v1/wizard/deploy` rejects a foreign tenant before writes;
- optionally verify member 403 when `THR_ADMIN_CONFIG_MEMBER_CREDENTIALS_FILE` is supplied, or require that fixture with `THR_ADMIN_CONFIG_REQUIRE_MEMBER=1`;
- GET `/v1/admin/models` for current LLM group values;
- PUT `/v1/admin/models/llm` with the same non-empty current values, avoiding provider inference;
- verify `/api/config` reads the saved tenant-scoped values and audit history;
- run a positive `/v1/wizard/deploy` on the synthetic tenant;
- verify wizard applied keys are readable through `/api/config` and present in audit history;
- verify tenant B does not receive synthetic tenant audit rows;
- reset only the wizard keys and the LLM admin model group that this proof wrote.

Command after READY:

```bash
PLAYWRIGHT_BROWSERS_PATH=<existing-playwright-path> \
THR_REAL_FLOW_OPS_CREDENTIALS_FILE=<fixture-path> \
THR_REAL_FLOW_FRONTEND_URL=https://127.0.0.1:5183 \
THR_REAL_FLOW_BACKEND_URL=http://127.0.0.1:8019 \
THR_ADMIN_CONFIG_V12_PHASE=run \
node .sisyphus/evidence/tool-admin-config-v12/run-admin-config-proof.mjs
```
