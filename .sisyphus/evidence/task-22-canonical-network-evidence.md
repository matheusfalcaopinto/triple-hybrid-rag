Task 22 canonical network evidence

Date: 2026-04-30

Focused component tests in `dashboard/frontend/src/components/Task22CanonicalContracts.test.tsx` assert these frontend network calls:

- Query Interface submits `POST /v1/query` with `X-Tenant-ID`, `X-Subject-ID`, and `X-Subject-Tenants`, and sends `explain: true` in the body.
- Graph Viewer loads `GET /v1/graphs?limit=1000` and entity details from `GET /v1/graphs/entities/{entity_id}` through the canonical hook.
- Database Browser loads `GET /v1/database/stats` and paginated documents from `GET /v1/documents?limit=25&offset=0`.
- File Upload lists durable ingestion status through `GET /v1/ingestion/jobs`; upload creation and `GET /api/info` remain documented compatibility surfaces because no `/v1` upload/info route exists in the current backend contract.

Verification commands run from `dashboard/frontend`:

- `npm test -- Task22CanonicalContracts.test.tsx --run`: 4 tests passed.
- `npm run build`: Vite/TypeScript build passed.
- `npx eslint src/components/QueryInterface.tsx src/components/GraphViewer.tsx src/components/DatabaseBrowser.tsx src/components/FileUpload.tsx src/hooks/useApi.ts src/components/Task22CanonicalContracts.test.tsx`: passed with no output.
