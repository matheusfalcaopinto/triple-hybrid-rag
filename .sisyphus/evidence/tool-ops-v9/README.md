# Ops/Vault/MCP/TLS/rate browser proof v9

Prepared valid-input runner only. Do not execute until root signals v9 is ready after the snapshot/materialize fix is live.

Expected services:

- Frontend: `https://127.0.0.1:5183`
- Backend: `https://127.0.0.1:8019`
- Credentials fixture: `/mnt/nvme1tb/.thr-completion-tmp-20260907/real-flow-ops-admin-credentials.json`

Run from repository root after v9-ready signal:

```bash
PLAYWRIGHT_BROWSERS_PATH=/mnt/nvme1tb/.thr-completion-tmp-20260907/playwright \
THR_REAL_FLOW_OPS_CREDENTIALS_FILE=/mnt/nvme1tb/.thr-completion-tmp-20260907/real-flow-ops-admin-credentials.json \
THR_REAL_FLOW_FRONTEND_URL=https://127.0.0.1:5183 \
THR_REAL_FLOW_BACKEND_URL=https://127.0.0.1:8019 \
node .sisyphus/evidence/tool-ops-v9/run-ops-vault-mcp-tls-rate-proof.mjs 2>&1 | tee .sisyphus/evidence/tool-ops-v9/run.log
```

The runner keeps required frontmatter as `tenant_id, source`; it does not inject file names as frontmatter keys. It requires `snapshot_export`, requires the materialize checkbox to exist and stay checked, selects a fresh report from the new run, rejects reports without `pass`, rejects `missing_agent_schema`, and revalidates the same report after reload.
