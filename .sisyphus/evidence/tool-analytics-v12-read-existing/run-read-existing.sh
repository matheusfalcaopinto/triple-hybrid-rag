#!/usr/bin/env bash
set -euo pipefail
artifact_dir="${THR_ANALYTICS_V12_READ_EXISTING_ARTIFACT_DIR:-.sisyphus/evidence/tool-analytics-v12-read-existing}"
mkdir -p "$artifact_dir"
: "${THR_REAL_FLOW_OPS_CREDENTIALS_FILE:?set credentials fixture path}"
: "${THR_REAL_FLOW_FRONTEND_URL:?set frontend URL}"
: "${THR_REAL_FLOW_BACKEND_URL:?set backend URL}"
export THR_ANALYTICS_V11_PHASE=read-existing
export THR_ANALYTICS_V11_ARTIFACT_DIR="${THR_ANALYTICS_V11_ARTIFACT_DIR:-.sisyphus/evidence/tool-analytics-v11}"
export THR_ANALYTICS_V11_STATE="${THR_ANALYTICS_V11_STATE:-.sisyphus/evidence/tool-analytics-v11/analytics-v11-state.json}"
node .sisyphus/evidence/tool-analytics-v11/run-analytics-api-acceptance.mjs 2>&1 | tee "$artifact_dir/read-existing.log"
cp .sisyphus/evidence/tool-analytics-v11/analytics-v11-read-existing-events.json "$artifact_dir/analytics-v12-read-existing-events.json"
cp .sisyphus/evidence/tool-analytics-v11/analytics-v11-read-existing-final.png "$artifact_dir/analytics-v12-read-existing-final.png"
