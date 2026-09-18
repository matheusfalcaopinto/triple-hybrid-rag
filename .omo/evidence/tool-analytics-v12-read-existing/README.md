# Analytics read-existing v12 proof

Prepared only. Run after backend READY post-restart. This reuses the already validated v11 analytics runner in `read-existing` mode and copies the output into this v12 evidence directory.

Required environment variables:

- `PLAYWRIGHT_BROWSERS_PATH`
- `THR_REAL_FLOW_OPS_CREDENTIALS_FILE`
- `THR_REAL_FLOW_FRONTEND_URL`
- `THR_REAL_FLOW_BACKEND_URL`

Command:

```bash
THR_REAL_FLOW_OPS_CREDENTIALS_FILE=<fixture-path> \
THR_REAL_FLOW_FRONTEND_URL=https://127.0.0.1:5183 \
THR_REAL_FLOW_BACKEND_URL=http://127.0.0.1:8019 \
.sisyphus/evidence/tool-analytics-v12-read-existing/run-read-existing.sh
```
