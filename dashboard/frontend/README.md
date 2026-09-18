# Dashboard Frontend

This React + TypeScript + Vite app is the browser client for the Triple-Hybrid-RAG
dashboard. It targets the FastAPI backend on port `8009` and should prefer
canonical `/v1/*` routes for new work while preserving documented `/api/*`
compatibility calls during migration.

## API Contract

Shared dashboard contracts live in `src/types/index.ts`. The hook layer imports and
re-exports selected shared types from `../types`; local legacy hook interfaces remain
only where the migration has not yet been completed.

| Method | Path | Frontend use |
|--------|------|--------------|
| `POST` | `/v1/query` | RAG Studio retrieval. |
| `GET` | `/v1/documents` | Database and document browser surfaces. |
| `GET` | `/v1/graphs` | Graph viewer data. |
| `GET` | `/v1/providers` | Provider inventory. |
| `GET` | `/v1/providers/config` | Redacted provider config snapshot. |
| `POST` | `/v1/providers/readiness` | Provider readiness check. |
| `GET` | `/v1/traces` | Trace list. |
| `GET` | `/v1/traces/{trace_id}` | Trace detail. |
| `POST` | `/v1/feedback` | Feedback capture. |

Compatibility routes such as `/api/config`, `/api/info`, `/api/ingest/upload`, and
`/api/tenants` are legacy dashboard support surfaces. They are not new-client
contracts.

## Provider Readiness UI

The readiness panel displays backend conditions named `Configured`, `PolicyAllowed`,
`EndpointSafe`, `Reachable`, `Authenticated`, `ModelCompatible`,
`DimensionsCompatible`, and `Ready`. Missing keys or policy blocks should render as
degraded/not-ready states, often with `connection_attempted: false`.

Fake and test-only providers must not appear as production-ready runtime options.
Live provider tests are opt in, and readiness shape alone is not live provider
evidence.

## Local Commands

Run these from `dashboard/frontend`:

```bash
npm run dev
npm run lint
npm run test
npm run build
```

Do not run `npm install` during routine verification unless dependency scope is
explicitly part of the task.
