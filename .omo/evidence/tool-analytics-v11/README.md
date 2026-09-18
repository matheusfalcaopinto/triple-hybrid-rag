# Analytics API acceptance proof v11

Prepared runner for the post-v11 backend. Do not execute against v10; root must signal v11 readiness first.

The runner uses the existing browser login flow, then sends authenticated `fetch` requests with `credentials: include` and `X-Tenant-ID`. It does not call LLM, OCR, embedding, reranker, external providers, Docker, npm, or CPU inference services.

Expected services after root signal:

- Frontend: `https://127.0.0.1:5183`
- Backend: `https://127.0.0.1:8019`
- Credentials fixture supplied through `THR_REAL_FLOW_OPS_CREDENTIALS_FILE` or `THR_REAL_FLOW_CREDENTIALS_FILE`.

Submit/read phase:

```bash
PLAYWRIGHT_BROWSERS_PATH=/mnt/nvme1tb/.thr-completion-tmp-20260907/playwright \
THR_REAL_FLOW_OPS_CREDENTIALS_FILE=<fixture-path> \
THR_REAL_FLOW_FRONTEND_URL=https://127.0.0.1:5183 \
THR_REAL_FLOW_BACKEND_URL=https://127.0.0.1:8019 \
THR_ANALYTICS_V11_PHASE=submit-and-read \
node .sisyphus/evidence/tool-analytics-v11/run-analytics-api-acceptance.mjs 2>&1 | tee .sisyphus/evidence/tool-analytics-v11/run.log
```

Post-restart read-only phase, after root restarts/reopens backend if applicable:

```bash
PLAYWRIGHT_BROWSERS_PATH=/mnt/nvme1tb/.thr-completion-tmp-20260907/playwright \
THR_REAL_FLOW_OPS_CREDENTIALS_FILE=<fixture-path> \
THR_REAL_FLOW_FRONTEND_URL=https://127.0.0.1:5183 \
THR_REAL_FLOW_BACKEND_URL=https://127.0.0.1:8019 \
THR_ANALYTICS_V11_PHASE=read-existing \
node .sisyphus/evidence/tool-analytics-v11/run-analytics-api-acceptance.mjs 2>&1 | tee .sisyphus/evidence/tool-analytics-v11/read-existing.log
```

Assertions:

- Valid `/v1/analytics/copula` with `tail: both` returns `200`, persisted `completed`, local upper/lower results and `external_services_used: false`.
- Invalid copula paired samples returns `422`; durable read of the supplied run ID returns persisted `failed` with empty response payload.
- Invalid causal input returns `422`; durable read of the supplied run ID returns persisted `failed` with empty response payload.
- Tenant B cannot read tenant A run IDs (`403` or `404`).
- The read-only phase reuses `analytics-v11-state.json` to prove durable reads after backend restart without creating new runs.
