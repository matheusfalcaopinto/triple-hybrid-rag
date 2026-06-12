# Task 1 Dashboard Audit - HITL Checkpoint A

Generated at: 2026-06-02T21:34:11+00:00

Purpose: Atlas should present this grouped dashboard issue inventory to the user and ask whether any missing pages, workflows, actions, or elements must be added before fix tasks begin.

Scope status: Needs user scope review. No issues were marked deferred_out_of_scope.

Evidence ledger: `.omo/evidence/dashboard-runtime-audit/issue-ledger.json`
Task copy: `.omo/evidence/task-1-dashboard-audit-ledger.json`

## API fetch / empty response handling
- DASH-AUDIT-006 [high, confirmed_static_contract_drift, open]: audit - expected 204/empty responses resolve without JSON parse errors. Actual: Shared fetch helper attempts JSON parse for every successful response.

## API routing / canonical v1 namespace
- DASH-AUDIT-005 [critical, confirmed_static_contract_drift, open]: audit - expected New dashboard APIs use root /v1/*; /api/* is compatibility-only. Actual: Production URL construction would send /v1 endpoints through /api/v1/*, contradicting canonical namespace.

## Analytics / nine visible engines
- DASH-AUDIT-011 [high, confirmed_static_contract_drift, open]: audit - expected Every visible analytics engine has a backend route or explicit unavailable state. Actual: Visible engines point to endpoints absent from backend route inventory.

## Backend tests / dashboard contracts
- DASH-AUDIT-003 [critical, confirmed_runtime_failure, open]: audit - expected Dashboard backend contract suite passes or reports only known pre-existing non-dashboard failures. Actual: 128 dashboard backend tests fail; earliest root symptom is missing _runtime_config_overrides in dashboard.backend.main during admin model cleanup.

## Build / whole frontend
- DASH-AUDIT-001 [critical, confirmed_runtime_failure, open]: audit - expected TypeScript build exits 0 for dashboard frontend. Actual: Build exits 2 with MetricsResponse, AdminModelSetup, ReviewQueue, and GPUTelemetry type errors.

## Chat / SSE stream
- DASH-AUDIT-008 [critical, confirmed_static_contract_drift, open]: audit - expected Chat uses a real canonical stream or documented degraded endpoint and shows visible failure on interruption. Actual: Chat points to nonexistent /api/chat/stream compatibility path.

## Claims & Evidence
- DASH-AUDIT-017 [high, suspicious_needs_reproduction, needs_user_review]: audit - expected Claims, evidence, citations, and chains render rows or clear empty states without schema crashes. Actual: Empty state works; populated schema compatibility remains unverified and known as likely drift from prior ledger.

## Core RAG / Query Interface
- DASH-AUDIT-004 [critical, confirmed_runtime_failure, open]: audit - expected Canonical /v1/query returns 2xx structured retrieval or honest degraded JSON. Actual: POST /v1/query returns 404 Not Found during smoke.

## Database Browser / document actions
- DASH-AUDIT-016 [high, suspicious_needs_reproduction, needs_user_review]: audit - expected Document actions propagate tenant context and wrong-tenant access returns 403/404 structured JSON. Actual: Document actions render but tenant safety/download auth was not reproduced in Task 1 baseline.

## GPU Telemetry
- DASH-AUDIT-015 [medium, suspicious_needs_reproduction, needs_user_review]: audit - expected Page shows honest unavailable/degraded state without console/network errors in all expected local modes. Actual: Disabled mode rendered gracefully, but static build/lint failures remain and enabled/unavailable behavior was not exercised.

## HTMX search
- DASH-AUDIT-014 [high, confirmed_static_contract_drift, open]: audit - expected HTMX search calls live retrieval or returns explicit degraded/no-backend state with no mock hits presented as real. Actual: HTMX search uses hardcoded mock hits and simple token overlap.

## History / replay action
- DASH-AUDIT-007 [high, confirmed_static_contract_drift, open]: audit - expected Replay navigates to retrieval/RAG page and repopulates the selected query. Actual: Replay callback is a no-op, so query text cannot be restored.

## Lint / whole frontend
- DASH-AUDIT-002 [high, confirmed_runtime_failure, open]: audit - expected ESLint exits 0. Actual: ESLint exits 1 with 22 errors and 8 warnings across AnalyticsPanel, ConfigPanel, DatabaseBrowser, FileUpload, GPUTelemetry, TenantContext, useGraphConfig, and types.

## Model Admin / governance
- DASH-AUDIT-010 [critical, confirmed_runtime_failure, open]: audit - expected Model Admin loads model groups and audit history from canonical admin model route without 404/type mismatches. Actual: Browser records 404 for /api/admin/models and build records AdminModelSetup contract/type failures.

## Pipeline Editor / export action
- DASH-AUDIT-012 [medium, confirmed_static_contract_drift, open]: audit - expected Export produces/downloads valid JSON artifact with version, nodes, edges, created_at, and source metadata. Actual: UI advertises console-only export success rather than a downloadable/backend-backed artifact.

## Review Queue / governance
- DASH-AUDIT-009 [critical, confirmed_runtime_failure, open]: audit - expected Review queue loads candidate facts or clear empty state from canonical /v1/review/queue without network errors. Actual: Browser records 404 for /api/admin/review-queue?tenant=default and build records ReviewQueue type mismatches.

## Setup Wizard / deploy action
- DASH-AUDIT-013 [medium, confirmed_static_contract_drift, open]: audit - expected Deploy calls backend, persists/applies safe draft, returns audit metadata, and only then sets success state. Actual: Deploy is local console logging plus optimistic success state.

## User Review Prompt
- Please confirm whether the listed dashboard pages/workflows/actions are complete for the repair scope.
- If any visible button, page, tab, workflow, or degraded-mode requirement is missing, identify it so the ledger can be extended before implementation tasks begin.
