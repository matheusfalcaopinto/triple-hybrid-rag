# Ops/Vault/MCP/TLS/rate browser proof

Prepared runner only. Do not execute until root signals v8 is ready.

Expected services:

- Frontend: `https://127.0.0.1:5183`
- Backend: `https://127.0.0.1:8019`
- Credentials fixture: `/mnt/nvme1tb/.thr-completion-tmp-20260907/real-flow-ops-admin-credentials.json`

Run from repository root after v8-ready signal:

```bash
THR_REAL_FLOW_OPS_CREDENTIALS_FILE=/mnt/nvme1tb/.thr-completion-tmp-20260907/real-flow-ops-admin-credentials.json \
THR_REAL_FLOW_FRONTEND_URL=https://127.0.0.1:5183 \
THR_REAL_FLOW_BACKEND_URL=https://127.0.0.1:8019 \
node .sisyphus/evidence/tool-ops-v8/run-ops-vault-mcp-tls-rate-proof.mjs 2>&1 | tee .sisyphus/evidence/tool-ops-v8/run.log
```

Artifacts:

- `ops-vault-mcp-tls-rate-events.json`
- `ops-vault-mcp-tls-rate-final.png`
- `ops-vault-mcp-tls-rate-failure.png` on failure

The runner redacts keys named like password, token, secret, api key, session, and cookie in its event log. It does not print the credentials file contents.
