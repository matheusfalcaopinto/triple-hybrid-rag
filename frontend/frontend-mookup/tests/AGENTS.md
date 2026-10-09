# FRONTEND TEST MECHANICS

## DISCOVERY
- From the active frontend directory, `package.json` runs
  `node --test --test-concurrency=1 tests/*.test.mjs`. Only matching `.test.mjs`
  files are Node test entrypoints; `.browser.fixture.tsx` files are loaded by
  Vite into Chromium from their browser test drivers, not by Node's test glob.
- Keep Node assertions in the `.browser.test.mjs` driver and rendered
  scenario assertions, controlled responses and `window.run...` entrypoints in its
  paired `.browser.fixture.tsx`. A static source check is not a lifecycle test.

## TEST LAYERS
| Layer | Files | Mechanism and evidence |
|-------|-------|------------------------|
| Node/client | `apiClient.test.mjs` | Transpile `src/api/client.ts` and services with TypeScript into a Node VM; inject `fetch`, storage and config to assert request contracts, Blob/JSON behavior and current-versus-stale 401 ownership without a browser. |
| Static | `useSSE.static.test.mjs` | Read hook source and assert ticket/scoping patterns; no mounted React hook, connection or retry lifecycle. |
| Rendered | `useSSE.browser.test.mjs` + `useSSE.browser.fixture.tsx` | Vite middleware serves a test HTML module to Chromium; the fixture mounts providers/hooks and fakes `fetch` and `EventSource` to control tickets, reconnects, invalidation, stale responses and unmounts. |
| Rendered media | `useWebRTCSignaling.browser.test.mjs` + `useWebRTCSignaling.browser.fixture.tsx` | Chromium renders hook/handoff flows, but the fixture replaces `getUserMedia`, `WebSocket`, `RTCPeerConnection` and media streams/tracks; assert state and cleanup, not media interoperability. |
| Product smoke | `product.browser.test.mjs` | Build/preview a production Vite bundle, migrate and seed isolated SQLite, start a local FastAPI control plane, then drive Chromium through real local API screens and readback. External call engine is fake and provider/CRM/media gates are disabled. |

## BROWSER HARNESS
- `browser-runtime.mjs` imports Playwright by package name or from
  `PLAYWRIGHT_MODULE_PATH` (the package directory containing `index.mjs`),
  and launches headless Chromium. Set `CHROME_EXECUTABLE_PATH` when its binary
  is outside Playwright discovery. Missing browser tooling must fail the gate.
- `acquireBrowserTestLock()` uses a shared exclusive file under the OS temp
  directory, also serializing separate test processes. Keep the release callback
  in `finally`; close page/browser, Vite/server and temporary resources there.
  Do not remove a lock owned by another running process.
- Fixture drivers wait for a `window.run...` entrypoint after navigation, then
  invoke it with `page.evaluate`. Preserve controlled async resolution and
  explicit unmount/reset so stale callback and cleanup assertions remain real.
- Product smoke uses `BACKEND_PYTHON` or `backend/.venv/bin/python`; preserve
  its disposable database, bounded pending-request checks, redacted diagnostics
  and cleanup rather than pointing it at a persistent service or real provider.

## VERIFICATION BOUNDARIES
- The parent `AGENTS.md` owns the all-test/type/build commands. For a focused
  Node regression, run `node --test tests/apiClient.test.mjs`; for a rendered
  regression, run its `.browser.test.mjs` driver with Node, not the TSX fixture.
- `npm run test:sse` runs only `useSSE.static.test.mjs`; it cannot replace the
  rendered SSE tests or the full frontend gate. See
  `docs/development/PROJECT_VERIFICATION.md` for environment and evidence scope.
- Chromium lifecycle fakes do not use a real microphone or negotiate real
  WebRTC audio, and neither these tests nor the local product smoke certify
  TURN/Coturn, external providers, deployed browser media or live readiness.
