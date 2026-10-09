# ACTIVE FRONTEND

## OVERVIEW
Active React/TypeScript/Vite control-center application. Package, lockfile and
TypeScript tooling exist locally but are not yet tracked release inputs.
Treat `../frontend-mookup-backup/` as a duplicate, not the active app.

## STRUCTURE
```
frontend/frontend-mookup/
├── src/main.tsx       # React bootstrap
├── src/App.tsx        # Route tree
├── src/api/           # API client, services, React Query hooks, types
├── src/components/    # Layout, preview overlay, reusable UI
├── src/pages/         # Route-level pages by product area
└── src/styles.css     # Handcrafted design tokens and app styling
```

## WHERE TO LOOK
| Task | Location | Notes |
|------|----------|-------|
| Add route/page | `src/App.tsx`, `src/pages/` | Routes are explicit; no file-based routing |
| API request behavior | `src/api/client.ts` | Auth headers, current-session 401 handling, errors, upload helper |
| React Query hook | `src/api/hooks/` | Hook layer over services |
| Simulator recovery | `src/pages/agents/AgentTest.tsx`, `src/api/services/simulations.ts`, `src/api/simulationRecovery.ts` | Keyed requests, GET readback, session-scoped recovery |
| Handoff/media | `src/pages/handoffs/HandoffsQueue.tsx`, `src/api/services/calls.ts`, `src/api/hooks/useWebRTCSignaling.ts` | Queue/claim/media-ticket and browser signaling |
| Auth state | `src/contexts/AuthContext.tsx` | Token storage is shared with API client |
| Global styling | `src/styles.css` | Tokens and layout styling are handcrafted |
| Preview visuals | `src/components/FeaturePreviewVisuals.tsx` | Largest TSX file; visual overlay/demo behavior |

## CONVENTIONS
- API base uses `VITE_API_BASE_URL`, otherwise the page origin in production or
  `http://localhost:8000` in development; `/api/v1` is appended in `src/config.ts`.
- The access token is stored under `access_token`; a current-session 401
  dispatches `auth:logout`. Do not assume a refresh-token flow exists.
- Operational routes use lazy imports in `App.tsx`; preserve route alignment
  with sidebar/layout navigation and the lazy-loading boundary.
- UI components under `src/components/ui/` mimic ShadCN naming but are local handcrafted components.
- Desktop-first mockup styling is centralized in CSS tokens, not Tailwind config.
- Simulator create and turn POSTs carry `client_request_key` / `client_turn_key`.
  After a lost POST response, recovery uses `findByRequestKey` /
  `findTurnByRequestKey` GET readback through the control plane, not a fresh
  key and duplicate POST.
- `simulationRecovery.ts` stores create keys, simulation IDs and pending turn keys
  in `sessionStorage` scoped to principal and establishment; `AgentTest.tsx`
  recovers by key/ID, loads turn history, and blocks submit on pending, uncertain
  or unavailable operations. A new simulation is an explicit user action.

## ANTI-PATTERNS
- Use the existing package/lock/TypeScript tooling; do not confuse untracked
  release inputs with missing local files. Prefer `npm ci` for reproducibility.
- Handoff queue/claim and voice-ticket requests use control-plane services;
  signaling WebSocket URLs use control-plane-issued tickets. Do not call private
  engine/runtime addresses directly from the UI.
- Do not add dependencies or generated UI libraries without explicit authorization.
- Do not describe knowledge mockups as connected to a live in-repo RAG implementation.

## GOTCHAS
- `useSSE` obtains a short-lived ticket through the authenticated API, then uses
  a `ticket` query parameter for `EventSource`; do not put the access token in
  stream URLs. Preserve tenant-scoped reconciliation and stale-result guards.
- Mock fallback is permitted only when `VITE_ENABLE_MOCK_DATA=true` and Vite is
  in development mode. Simulator requests default to fake provider mode and
  disable live provider access; neither mocks nor media/socket/peer test doubles
  establish live browser, TURN, provider or deployment readiness.
- Known lint/a11y pain points include interactive `div`s, missing button `type`, label/control mismatches, and media caption warnings.

## VERIFY
```bash
npm test
npm exec tsc -- --noEmit
npm run build
```

`build` runs Vite, not TypeScript; there is no `npm run lint` script. The root
`scripts/verify_p0_p1.sh frontend` gate runs all tests, type checking and build.
Browser tests need provisioned Playwright/Chromium; see
`docs/development/PROJECT_VERIFICATION.md` from the repository root. Keep
fixture-specific browser and API test mechanics in `tests/AGENTS.md`, not here.
