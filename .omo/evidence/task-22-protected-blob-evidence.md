Task 22 protected image/download evidence

Date: 2026-04-30

Protected resource behavior implemented in `dashboard/frontend/src/hooks/useApi.ts` and `dashboard/frontend/src/components/DatabaseBrowser.tsx`:

- `fetchV1Blob` injects `X-Tenant-ID`, `X-Subject-ID`, and `X-Subject-Tenants` on blob requests.
- Document downloads use `GET /v1/documents/{document_id}/download`, convert the response to an object URL, and trigger a local anchor download. The previous unauthenticated `window.open('/api/documents/{id}/download')` path was removed.
- Chunk images use `GET /v1/chunks/{chunk_id}/image`, convert the response to an object URL, and render the object URL. The previous raw `<img src="/api/chunks/{chunk_id}/image">` route was removed.
- Focused tests assert the tenant/subject headers on protected downloads and object URL creation.

Search evidence after migration:

- Focused grep for `/api/retrieve`, `/api/graph`, `/graph/entity`, `window.open`, `alert(`, and `confirm(` across Task 22 files returned no matches.
- The remaining `src={imageUrl}` match is an object URL created from an authenticated `/v1/chunks/{chunk_id}/image` fetch, not a tenant-sensitive raw route.
