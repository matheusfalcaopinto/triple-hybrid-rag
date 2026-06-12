## 2026-05-13 Task 2 repair
- Atlas flagged `/v1/graphs/entities/{entity_id}` claim-chain enrichment as outside Task 2 scope. The repair removed that versioned entity endpoint enrichment call and its unused helper, leaving overlay computation and pagination scoped to `/v1/graphs` only.

2026-05-13 Task 3 dependency placement repair
- `npm install -D @types/d3` in `dashboard/frontend` moved `@types/d3` out of `dependencies` and into `devDependencies` while preserving `d3`, `reagraph`, and `reakeys`.
- `npm list d3` still reports `d3@7.9.0`, and `npx tsc --noEmit` stayed clean after the manifest fix.

2026-05-13 Task 4 paginated fixture repair
- Atlas validation found `graph-paginated.json` was still a tiny 2-node-per-page smoke payload.
- Rebuilt the fixture as a 250-node `page1` and 250-node `page2` split with page-local edge references, full backend overlay objects, `page1.pagination.next_cursor` linking to page2, and coherent 500-node / 751-edge totals.

2026-05-13 Task 4 TypeScript JSON import repair
- Direct JSON imports widened nested overlay tone literals to `string`, which prevented assigning fixture modules to `GraphData` without weakening the production types.
- Added a minimal fixture-local validator module at `dashboard/frontend/src/__fixtures__/graph-fixtures.ts` that imports the JSON payloads, checks overlay indicator tones at runtime, and exports `GraphData`-typed fixtures for future test imports.

2026-05-13 Task 5 renderer notes
- No blocking implementation issues found. Biome LSP required the new loading status wrappers to use semantic `<output>` elements and the empty-state SVG to include a `<title>` before changed-file diagnostics were clean.

2026-05-13 Task 5 focused lint repair
- Removed non-component color helper exports from `D3GraphViewer.tsx` and changed the focused test to assert the expected `SELF_REFERENCE` stroke directly, satisfying `react-refresh/only-export-components` without weakening renderer coverage.
- Captured the mounted SVG element before the effect cleanup closure so D3-owned children are still removed while satisfying the `react-hooks/exhaustive-deps` cleanup warning.
- `npm run lint -- src/components/D3GraphViewer.tsx src/components/D3GraphViewer.test.tsx` still reports only the known unrelated `ProviderConfig.tsx` and `useLlmProviderProfiles.test.tsx` issues; direct ESLint on the D3 viewer files is clean.

2026-05-13 Task 6 build typing repair
- `npm run build` caught that `Window` alone does not expose constructor properties such as `MouseEvent` under the project build config, even though focused `tsc --noEmit` had passed previously.
- The D3 drag-pan test now narrows the SVG owner window to `Window & typeof globalThis` before constructing owner-window `MouseEvent`s and still defines `event.view` for D3's jsdom drag path.
- Focused Vitest, `npx tsc --noEmit --pretty false`, and `npm run build` pass after the repair; build emits only Vite's large-chunk warning for the existing `GraphViewer` bundle.

2026-05-13 Task 8 standalone detail limitation
- `D3GraphViewer` has no existing entity-details callback prop or API hook, so `View Details` opens the local overlay-backed detail panel instead of loading richer `/v1/graphs/entities/{id}` details.
- `npm run build` caught that `interface GraphContextMenuState extends GraphSelection` was invalid under project-reference typechecking because `GraphSelection` is a union; changing it to an intersection type alias fixed the build.

2026-05-13 Task 9 opacity acceptance repair
- Atlas verification found filtered D3 nodes used/tested opacity `0.12`; Task 9 acceptance requires non-matching search/type-filtered nodes to dim to exactly `0.15` while matching nodes stay at `1`.
- Repaired `FILTERED_NODE_OPACITY` and the focused search assertion only, preserving imperative filtering and existing edge opacity behavior.

2026-05-14 Task 12 browser QA limitation
- Playwright instructions were loaded, but direct browser QA against `D3GraphViewer` was not feasible in this task because the Vite app still routes the graph page through legacy `GraphViewer`, and adding a temporary production or test harness file would violate the task's file-scope restriction.

2026-05-14 Task 12 repair browser QA limitation
- The browser-level smoke remains infeasible for the repair for the same reason: the runnable Vite route still mounts legacy `GraphViewer`, and the repair scope explicitly allows edits only to the two D3 viewer target files plus append-only notepads. Vitest/jsdom now covers the requested settings open/change/SVG-preservation smoke path instead.

2026-05-14 Task 13 repair
- The previous D3 viewer implementation had no standalone internal loading path, no cursor-aware Load More control, and `useApi.ts` omitted the graph `cursor` query parameter. The repair keeps prop-driven controlled mode unchanged and adds cursor pagination only when `graphData` is omitted.

2026-05-14 Task 13 append-runtime repair
- Atlas found the first Task 13 repair still rebuilt D3 children on page append because React `graphData` changes triggered effect cleanup and `svg.selectAll('*').remove()`. The follow-up keeps full cleanup for resets/non-additive data, but additive cursor pages now use keyed D3 joins inside the existing runtime so old node and edge elements are preserved.

2026-05-14 Task 14 browser QA limitation
- Browser-level shortcut smoke was not run because the runnable Vite graph route still mounts legacy `GraphViewer`, and adding a temporary route or harness would violate the task's file-scope restriction. Focused Vitest/jsdom coverage exercises the D3 keyboard listener directly instead.

2026-05-14 Task 15 browser QA limitation
- Browser-level PNG export smoke was not run for the same route limitation: `App.tsx` still lazy-loads legacy `GraphViewer` for the graph page, and adding a temporary D3 route or harness would violate the allowed file scope. Focused Vitest/jsdom coverage exercises the D3 export button and shortcut paths directly instead.

2026-05-14 Task 16 StrictMode loading regression
- The uncontrolled loader had an `initialLoadStartedRef` gate that blocked the real second StrictMode mount from issuing its fetch after the first setup/cleanup replay. Removing that one-shot gate let the live `#/graph` route finish rendering `graph-svg` once `/v1/graphs` resolved.
