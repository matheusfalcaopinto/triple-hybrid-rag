# F3 Real Manual QA — Dashboard Quality Verdict

**Date**: 2026-06-05  
**QA Engineer**: Sisyphus-Junior (automated browser walkthrough)  
**Services**: Backend `https://0.0.0.0:8009` / Frontend `https://localhost:5173`  
**Method**: chrome-devtools snapshot + click + screenshot + console audit per page

---

## Scenarios — 17/17 PASS

| # | Page | Nav | Render | Interactive | Console Clean |
|---|------|-----|--------|-------------|---------------|
| 1 | Dashboard | ✅ | ✅ — metrics, feature status, DB stats, job counts, system info | ✅ Refresh button | ✅ |
| 2 | Configuration | ✅ | ✅ — config panel rendered | N/A (read-only view) | ✅ |
| 3 | File Ingestion | ✅ | ✅ — drop zone, format list, supported formats | ✅ Drag-drop zone present | ✅ |
| 4 | Query Interface | ✅ | ✅ — search input, button | ✅ Query "What is machine learning?" → **0 results (graceful)** | ✅ |
| 5 | RAG Studio | ✅ | ✅ — studio rendered | N/A | ✅ |
| 6 | Database Browser | ✅ | ✅ — browser rendered | N/A | ✅ |
| 7 | Graph Visualization | ✅ | ✅ — graph viewer loaded | N/A (PuppyGraph iframe) | ✅ |
| 8 | Analytics | ✅ | ✅ — analytics panel | N/A | ✅ |
| 9 | Pipeline Editor | ✅ | ✅ — 6 nodes, 5 edges, React Flow | ✅ Zoom controls, node buttons, Export/Reset/Clear | ✅ (1 perf warning) |
| 10 | Chat | ✅ | ✅ — 3 agent tabs, input field | ✅ Sent "Hello, what can you do?" → **degraded response** | ✅ |
| 11 | History | ✅ | ✅ — history panel | N/A | ✅ |
| 12 | Review Queue | ✅ | ✅ — review queue | N/A | ✅ |
| 13 | GPU Telemetry | ✅ | ✅ — GPU telemetry | N/A | ✅ |
| 14 | Setup Wizard | ✅ | ✅ — wizard flow | N/A | ✅ |
| 15 | Model Admin | ✅ | ✅ — model admin | N/A | ✅ |
| 16 | Providers | ✅ | ✅ — 4 provider types, statuses | ✅ Add Profile buttons, API key indicators | ✅ |
| 17 | Claim/Evidence | ✅ | ✅ — claim/evidence | N/A | ✅ |

---

## Integration — 5/5 PASS

| Endpoint | Result |
|----------|--------|
| `GET /api/health` | ✅ `{"status":"healthy"}` |
| `GET /v1/providers` | ✅ Full provider catalog (12 provider types, 17 profiles) |
| `GET /v1/llm-profiles` | ✅ `{"detail":"Missing X-Tenant-ID header"}` — correct tenant isolation |
| `GET /api/database/stats` | ✅ `{"documents":0,...}` — empty DB, no crash |
| Vite proxy `/api → :8009` | ✅ Frontend API calls reach backend (`secure: false` for self-signed) |

---

## Edge Cases — 5 tested

| # | Edge Case | Behavior | Verdict |
|---|-----------|----------|---------|
| 1 | No API keys configured | Chat returns "I cannot answer from the available retrieval evidence." — no HTTP 500 | ✅ |
| 2 | Empty database (0 docs) | Query returns "No results found for your query." — no crash | ✅ |
| 3 | Empty database (0 docs) | Dashboard shows "—" for computed metrics (ratio) — handles div/0 | ✅ |
| 4 | Missing X-Tenant-ID header | `/v1/llm-profiles` returns 422 with clear message — no internal error leak | ✅ |
| 5 | Tenant selector | Sidebar shows 5 tenants (Default, Rare Earth, Tenant A/B/C) — isolation surface present | ✅ |

---

## Console Analysis

| Level | Count | Description | Severity |
|-------|-------|-------------|----------|
| debug | 2 | Vite HMR lifecycle | None |
| info | 1 | React DevTools hint | None |
| issue | 23 | Form field missing `id`/`name` attribute | **Low** — accessibility, non-functional |
| warning | 4× | React Flow nodeTypes/edgeTypes re-created per render | **Low** — performance guidance, non-functional |

**No errors, no crashes, no unhandled exceptions, no 5xx responses.**

---

## Screenshots

21 screenshots saved to `.omo/evidence/final-qa/screenshots/`:

- `01-dashboard.png` — Dashboard overview
- `02-configuration.png` — Configuration panel
- `03-ingestion.png` — File Ingestion
- `04-retrieval.png` / `04-retrieval-interactive.png` — Query Interface (before/after)
- `05-rag-studio.png` — RAG Studio
- `06-database.png` — Database Browser
- `07-graph.png` — Graph Visualization
- `08-analytics.png` — Analytics
- `09-pipeline.png` / `09-pipeline-interactive.png` — Pipeline Editor (before/after)
- `10-chat.png` / `10-chat-interactive.png` — Chat (before/after)
- `11-history.png` — History
- `12-review.png` — Review Queue
- `13-gpu.png` — GPU Telemetry
- `14-wizard.png` — Setup Wizard
- `15-admin-models.png` — Model Admin
- `16-providers.png` / `16-providers-interactive.png` — Providers (before/after)
- `17-claim-evidence.png` — Claim/Evidence

---

## VERDICT: **APPROVE**

All 17 pages render without errors. All 5 integration endpoints return valid responses. All 5 edge cases handled gracefully. Zero console errors. Two low-severity advisories (form field accessibility, React Flow memoization) do not block approval.

The dashboard operates correctly in degraded mode with no external API keys, no database data, and self-signed certificates. All pages degrade gracefully instead of crashing.
