# AI Telephony Platform Frontend

This is the active React/TypeScript/Vite application for the voice-product
control plane. Operational routes cover establishments/members, agents, calls,
campaigns/leads, handoffs, reports and settings. Local implementation and browser
tests do not certify live calling, CRM or WebRTC media.

## Getting started

Package, lockfile and TypeScript tooling exist in this working tree. They must
be included deliberately in the release snapshot; they are not yet tracked at
the current checkpoint. With the documented Node/browser environment available:

```bash
npm ci
npm run dev
```

The default development API origin is `http://localhost:8000`; production uses
the page origin. `VITE_API_BASE_URL` overrides the origin, and the client appends
`/api/v1`. Route requests, SSE admission and media signaling go through the
control plane, never directly to private engine/runtime addresses.

React Query handles tenant-aware server state; the authenticated workspace
selector and API client guard stale results. `VITE_ENABLE_MOCK_DATA=true` enables
fallback only in local development and is ignored in production builds.

## Available scripts

- `npm run dev` – start the Vite dev server
- `npm run build` – build the production bundle (does not run type checking)
- `npm run preview` – preview the production build
- `npm test` – run all tests in ordered file execution
- `npm run test:sse` – run only the static SSE checks, not the full browser gate
- `npm exec tsc -- --noEmit` – type-check; there is no `lint` npm script

From the repository root, `bash scripts/verify_p0_p1.sh frontend` runs all tests,
TypeScript and the production build. Browser tests require provisioned Playwright
and Chromium; use `PLAYWRIGHT_MODULE_PATH` / `CHROME_EXECUTABLE_PATH` if discovery
requires explicit paths. See the
[verification guide](../../docs/development/PROJECT_VERIFICATION.md).

## Knowledge UI status

Knowledge-management screens are not a connected ingestion or RAG workflow;
the in-repo RAG implementation was intentionally removed. Textual CRM knowledge
lookup is a separate candidate tool-gateway capability.
Other unavailable product routes are explicitly gated. Pending invitations do
not mean email delivery, and password recovery is not a completed workflow.

## Project structure

```
src/
  components/      # Layout, reusable UI
  api/             # Control-plane services, hooks and types
  contexts/        # Authentication
  pages/           # Operational routes and explicitly unavailable surfaces
  stores/          # Workspace/app state
tests/             # Static, rendered lifecycle and real local-API browser tests
```

The styling is implemented with handcrafted CSS tokens for quick iteration and to mirror the tonal qualities of the intended design system (primary indigo, deep surfaces, and soft gradients).

Lifecycle tests use fake media/socket/peer APIs. Actual browser/Coturn/provider
media, broader accessibility and representative-data performance remain separate
qualification work. Do not modify the sibling backup directory for active work.
