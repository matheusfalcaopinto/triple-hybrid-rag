# Graph Rendering Migration: reagraph/WebGL → D3.js/SVG

## TL;DR
> **Summary**: Migrate graph rendering from reagraph (WebGL) to D3.js (SVG) following MiroFish's lightweight approach. Move overlay computation to backend. Add cursor-based progressive loading.
> **Deliverables**: New D3GraphViewer.tsx, updated /v1/graphs API with overlays + pagination, removed reagraph/reakeys deps, full E2E test coverage.
> **Effort**: Large (backend API change + 3K-line component rewrite + test suite)
> **Parallel**: YES — 4 waves
> **Critical Path**: Backend schema → Frontend renderer → Feature reintegration → Cleanup

## Context

### Original Request
User removed the 1K node/edge limit in the graph viewer. Loading became extremely slow, interactions cause browser crashes. MiroFish (/mnt/nvme1tb/repos/MiroFish) was identified as a reference for lightweight, performant graph rendering.

### Interview Summary
- **Library choice**: MiroFish uses raw D3.js v7.9.0 with SVG (no pre-built graph library)
- **Migration decision**: Full migration to D3/SVG, no hybrid mode
- **3D features**: Dropped entirely (rotate/orbit camera modes). 2D pan+zoom only.
- **Overlay system**: Moved to backend — /v1/graphs returns pre-computed overlay indicators per node/edge
- **Progressive loading**: Cursor-based pagination, not streaming
- **Component structure**: Single file (D3GraphViewer.tsx), following MiroFish's pattern
- **Test strategy**: Full coverage — vitest unit tests + Playwright E2E
- **Dependency**: Remove reagraph v4.24.2 and reakeys v2.0.4

### Metis Review (gaps addressed)
- **Performance targets**: Defined — 500 nodes initial load <2s, 2K nodes pan/zoom >30fps, 10K nodes must not crash tab
- **Feature parity checklist**: Explicitly listed in Must Have section
- **Overlay schema**: Explicit `GraphOverlayIndicators` type defined
- **Deterministic tests**: Fixed simulation tick count + animation disabled + seeded fixtures
- **PNG export**: SVG → foreignObject → canvas → PNG pipeline
- **Rollback**: Git branch strategy; dependency removal only after E2E parity passes
- **License**: MiroFish is AGPL-3.0 — inspiration only, zero code copying
- **Dependency check**: reagraph/reakeys only used in GraphViewer.tsx — safe to remove

## Work Objectives

### Core Objective
Replace reagraph/WebGL-based graph rendering with D3.js/SVG-based rendering that is lightweight, performant, and does not cause browser crashes at any dataset size.

### Deliverables
1. Updated `/v1/graphs` API with pre-computed overlay indicators and cursor pagination
2. New `D3GraphViewer.tsx` component (React + D3.js SVG force simulation)
3. All existing graph features preserved (search, filters, detail panel, legend, settings, keyboard shortcuts, PNG export)
4. `reagraph` and `reakeys` removed from dependencies
5. Full test suite: vitest unit + Playwright E2E

### Definition of Done
- `d3` (v7) installed, `reagraph` and `reakeys` removed from package.json
- Zero `import ... from 'reagraph'` or `import ... from 'reakeys'` in codebase
- Graph renders SVG nodes/edges with force-directed layout in <2s for 500-node dataset
- Pan/zoom/tap-drag all work via D3 behaviors
- Node/edge click opens detail panel with pre-computed overlay indicators
- All existing filter dropdowns work (type, relation, review status, claim status, source type, temporal validity, vault_id)
- Progressive loading via `next_cursor` fetches next batch on scroll-to-bottom or load-more button
- Keyboard shortcuts functional (zoom in/out, fit view, center, export) via custom useHotkeys hook
- PNG export produces valid PNG from SVG canvas
- Component unmounts cleanly (simulation stops, listeners removed, fetches aborted)
- All vitest tests pass, all Playwright E2E scenarios pass
- `uv run ruff check src/` and `uv run ruff format --check src/` pass for backend changes
- `npm run lint -- src/components/D3GraphViewer.tsx` passes

### Must Have (Feature Parity Checklist)
- [x] Force-directed layout (2D)
- [x] Pan (drag canvas)
- [x] Zoom (scroll wheel)
- [x] Node drag
- [x] Node click → detail panel
- [x] Edge click → detail panel
- [x] Node/edge overlay indicators
- [x] Search/filter by entity name
- [x] Type filter dropdown (entity types)
- [x] Backend entity/relation type filters
- [x] Review status overlay filter
- [x] Claim status overlay filter
- [x] Source type overlay filter
- [x] Relation type overlay filter
- [x] Temporal validity overlay filter
- [x] Vault ID filter (obsidian)
- [x] Obsidian Links / Obsidian Embeds quick-filters
- [x] Legend (entity types + relation types)
- [x] Settings panel (link distance, node repulsion, force charge, clustering toggle, node sizing, show arrows, edge labels toggle, animation toggle, lasso selection)
- [x] Keyboard shortcuts (mod+shift+I/O/F/C/E)
- [x] PNG export
- [x] Refresh data button
- [x] Loading/error/empty states
- [x] Ontology status panel
- [x] OverlayReviewList (floating indicator panel)
- [x] Context menu (View Details, Center, Focus)

### Must NOT Have (guardrails, AI slop patterns, scope boundaries)
- MUST NOT reintroduce WebGL or canvas-based rendering
- MUST NOT keep reagraph as secondary/fallback renderer
- MUST NOT add new graph features (clustering, community detection, new layout algorithms, 3D views)
- MUST NOT copy MiroFish code directly (AGPL-3.0 license — inspiration only)
- MUST NOT compute overlaySummary() on the frontend for initial render (backend provides pre-computed indicators)
- MUST NOT load all nodes/edges into initial render (max 500 via pagination)
- MUST NOT split production component into multiple files
- MUST NOT change the visual design theme or color palette
- MUST NOT introduce new external dependencies beyond d3 and @types/d3
- MUST NOT break the existing GraphViewer.test.tsx until replacement tests pass

## Verification Strategy
> ZERO HUMAN INTERVENTION - all verification is agent-executed.
- **Test decision**: Full test coverage (vitest unit + Playwright E2E). Tests created alongside implementation, not after.
- **Framework**: vitest (unit) + @playwright/test (E2E)
- **QA policy**: Every implementation task has corresponding test scenarios (happy + failure)
- **Evidence**: .sisyphus/evidence/task-{N}-{slug}.{ext}

## Execution Strategy
### Parallel Execution Waves
> Target: 4-6 tasks per wave

**Wave 1** (Foundation — Backend + Types + Dependencies):
Tasks 1-4: Overlay schema, backend API, D3 install, test fixtures

**Wave 2** (Core D3 Renderer):
Tasks 5-8: Force simulation, zoom/pan, drag, click+detail panel

**Wave 3** (Feature Integration):
Tasks 9-13: Search, filters, legend, settings panel, progressive loading

**Wave 4** (Polish + Cleanup):
Tasks 14-17: Keyboard shortcuts, PNG export, dependency removal, E2E tests

### Dependency Matrix
| Task | Blocks | Blocked By |
|------|--------|------------|
| 1. Overlay schema types | 2, 5 | — |
| 2. Backend /v1/graphs update | 5 | 1 |
| 3. Install D3 + update types | 5 | — |
| 4. Test fixtures | 5, 14 | 1 |
| 5. Core D3 renderer | 6, 7, 8, 9, 10, 11, 12 | 2, 3, 4 |
| 6. Zoom/pan | — | 5 |
| 7. Node drag | — | 5 |
| 8. Click selection + detail | — | 5 |
| 9. Search | — | 5 |
| 10. Filters | — | 5, 2 |
| 11. Legend | — | 5 |
| 12. Settings panel | 13 | 5 |
| 13. Progressive loading | — | 5, 2, 12 |
| 14. Keyboard shortcuts | — | 5 |
| 15. PNG export | — | 5 |
| 16. Dependency removal | — | 15 (all features done) |
| 17. E2E test suite | — | 6-15 |
| F1-F4. Final verification | — | 1-17 |

### Agent Dispatch Summary
| Wave | Tasks | Categories |
|------|-------|------------|
| 1 | 1-4 | quick (types), unspecified-high (backend), quick (deps), quick (fixtures) |
| 2 | 5-8 | unspecified-high (all — core renderer is complex) |
| 3 | 9-13 | unspecified-high (filters, progressive loading), quick (legend, search) |
| 4 | 14-17 | quick (shortcuts, export, deps), unspecified-high (E2E) |
| Final | F1-F4 | oracle (x2), unspecified-high (x2) |

---

## TODOs
> Implementation + Test = ONE task. Never separate.
> EVERY task MUST have: Agent Profile + Parallelization + QA Scenarios.

- [x] 1. Define Overlay Indicator Schema + Frontend Types

  **What to do**: Define `GraphOverlayIndicators` interface in `dashboard/frontend/src/types/index.ts`. This replaces the frontend-side `overlaySummary()` computation. Each node and edge in the API response will carry pre-computed `overlay` fields from the backend. Also define `GraphPagination` type for cursor-based progressive loading.

  **Must NOT do**: Do NOT keep the existing `overlaySummary()` function for the initial render path. Do NOT define indicators that require frontend-side metadata parsing.

  **Recommended Agent Profile**:
  - Category: `quick` — Reason: Pure type definitions, no runtime logic
  - Skills: `[]`
  - Omitted: `playwright` — no browser interaction

  **Parallelization**: Can Parallel: YES | Wave 1 | Blocks: Tasks 2, 5 | Blocked By: —

  **References**:
  - Pattern: `dashboard/frontend/src/types/index.ts:592-633` — existing GraphNode/GraphEdge types
  - Pattern: `dashboard/frontend/src/components/GraphViewer.tsx:36-62` — current OverlaySummary/OverlayIndicator types to migrate
  - API: `dashboard/frontend/src/hooks/useApi.ts:345-356` — graphQueryString for understanding filter params

  **Acceptance Criteria** (agent-executable only):
  - [ ] `GraphOverlayIndicators` type has: `reviewStatus`, `claimStatus`, `sourceType`, `relationType`, `temporalValidity`, `authoritative`, `obsidianState`, `claimIds`, `conflictIds`, `supersedesId`, `supersededById`, `invalidatedById`, `currentClaimId`, `evidenceId`, `reviewItemId`, `sourceId`, `exportSnapshotId`, `indicators` (array of `{key, label, tone}`)
  - [ ] `GraphPagination` type has: `next_cursor: string | null`, `has_more: boolean`, `total_nodes: number`, `total_edges: number`
  - [ ] `GraphNode` interface extended with optional `overlay?: GraphOverlayIndicators`
  - [ ] `GraphEdge` interface extended with optional `overlay?: GraphOverlayIndicators`
  - [ ] `GraphData` interface extended with optional `pagination?: GraphPagination`
  - [ ] `GraphQueryOptions` interface extended with optional `cursor?: string`
  - [ ] `npm run lint -- src/types/index.ts` passes

  **QA Scenarios** (MANDATORY):
  ```
  Scenario: TypeScript compilation succeeds with new types
    Tool: Bash
    Steps: Run `npx tsc --noEmit` in dashboard/frontend
    Expected: Zero type errors for the new overlay/pagination types
    Evidence: .sisyphus/evidence/task-1-types-compile.txt

  Scenario: Existing GraphData consumers still type-check
    Tool: Bash
    Steps: Run `npx tsc --noEmit` and verify no errors in GraphViewer.tsx or useApi.ts
    Expected: No new red squiggles or build failures
    Evidence: .sisyphus/evidence/task-1-types-backcompat.txt
  ```

  **Commit**: YES | Message: `feat(types): add GraphOverlayIndicators and pagination types for D3 migration` | Files: `dashboard/frontend/src/types/index.ts`

- [x] 2. Backend: Add Overlay Computation + Pagination to /v1/graphs

  **What to do**: Update the `/v1/graphs` endpoint in `dashboard/backend/main.py` to:
  1. Pre-compute overlay indicators for every returned node and edge (mirror the logic currently in frontend `overlaySummary()`)
  2. Add cursor-based pagination with `limit`, `cursor` query params
  3. Return `pagination` metadata in response (`next_cursor`, `has_more`, `total_nodes`, `total_edges`)
  4. Default `limit=500` if not specified
  5. Accept existing filter params unchanged

  **Must NOT do**: Do NOT change the existing filter parameter names or behavior. Do NOT remove the `limit` param — keep it but add `cursor`. Do NOT paginate edges independently of nodes (return edges connected to the paginated node set). Do NOT modify the `/v1/graphs/entities/{id}` endpoint.

  **Recommended Agent Profile**:
  - Category: `unspecified-high` — Reason: Complex backend logic spanning database queries + overlay computation + pagination
  - Skills: `[]`
  - Omitted: `playwright`, `frontend-ui-ux` — backend-only task

  **Parallelization**: Can Parallel: NO (depends on Task 1) | Wave 1 | Blocks: Tasks 5, 10, 13 | Blocked By: Task 1

  **References**:
  - Pattern: `dashboard/frontend/src/components/GraphViewer.tsx:348-452` — overlaySummary() logic to replicate in Python
  - API: `dashboard/frontend/src/hooks/useApi.ts:345-356` — graphQueryString for existing query params
  - Types: `dashboard/frontend/src/types/index.ts:592-660` — GraphNode, GraphEdge, GraphData, GraphQueryOptions, V1GraphResponse
  - Backend: `dashboard/backend/main.py` — existing /v1/graphs endpoint (search for `@app.get("/v1/graphs")`)

  **Acceptance Criteria** (agent-executable only):
  - [ ] GET `/v1/graphs?limit=500` returns at most 500 nodes with pre-computed `overlay` field
  - [ ] Every returned node has `overlay.indicators` array (may be empty)
  - [ ] Every returned edge has `overlay` field with at least `relationType` and `indicators`
  - [ ] Response includes `pagination: { next_cursor, has_more, total_nodes, total_edges }`
  - [ ] GET `/v1/graphs?limit=500&cursor=<next_cursor>` returns next page
  - [ ] GET `/v1/graphs?limit=500&review_status=promoted` filters and returns ≤500
  - [ ] GET `/v1/graphs?entity_type=PERSON&limit=500` filters correctly
  - [ ] `uv run ruff check dashboard/backend/main.py` passes
  - [ ] `uv run ruff format --check dashboard/backend/main.py` passes

  **QA Scenarios** (MANDATORY):
  ```
  Scenario: Happy path — fetch first 500 nodes with overlays
    Tool: Bash (curl against running backend)
    Steps: Start backend, POST /v1/graphs or GET /v1/graphs?limit=500
    Expected: 200 response with nodes having overlay.indicators, pagination.has_more set correctly
    Evidence: .sisyphus/evidence/task-2-backend-happy.json

  Scenario: Pagination — fetch page 2
    Tool: Bash
    Steps: GET /v1/graphs?limit=500&cursor=<next_cursor from previous>
    Expected: 200 response with different nodes, next_cursor updated or null if last page
    Evidence: .sisyphus/evidence/task-2-backend-pagination.json

  Scenario: Empty graph
    Tool: Bash
    Steps: GET /v1/graphs?limit=500 on empty database
    Expected: 200 response with nodes=[], edges=[], pagination.has_more=false, total_nodes=0
    Evidence: .sisyphus/evidence/task-2-backend-empty.json

  Scenario: Filter with no results
    Tool: Bash
    Steps: GET /v1/graphs?limit=500&review_status=nonexistent
    Expected: 200 response with nodes=[], total_nodes=0
    Evidence: .sisyphus/evidence/task-2-backend-filter-empty.json
  ```

  **Commit**: YES | Message: `feat(backend): add overlay computation and cursor pagination to /v1/graphs` | Files: `dashboard/backend/main.py`

- [x] 3. Install D3.js + Update Dependencies

  **What to do**: Add `d3` and `@types/d3` to the frontend, remove `reagraph` and `reakeys`. Update `package.json` and `package-lock.json`. Verify imports.

  **Must NOT do**: Do NOT remove reagraph/reakeys until all imports are verified gone (Task 16 handles this). This task only ADDS d3. Do NOT touch any source files.

  **Recommended Agent Profile**:
  - Category: `quick` — Reason: Simple npm install + package.json edit
  - Skills: `[]`
  - Omitted: all — trivial dependency management

  **Parallelization**: Can Parallel: YES | Wave 1 | Blocks: Task 5 | Blocked By: —

  **References**:
  - Pattern: `dashboard/frontend/package.json:21-22` — current deps
  - External: `d3` npm package v7.x, `@types/d3` for TypeScript

  **Acceptance Criteria** (agent-executable only):
  - [ ] `npm install d3 @types/d3` succeeds
  - [ ] `d3` appears in `package.json` dependencies with version ^7.x
  - [ ] `@types/d3` appears in `package.json` devDependencies
  - [ ] `npx tsc --noEmit` passes (no D3 type errors)
  - [ ] `npm list d3` shows installed version

  **QA Scenarios** (MANDATORY):
  ```
  Scenario: D3 imports work in TypeScript
    Tool: Bash
    Steps: Create temp file `import * as d3 from 'd3'; console.log(d3.version);` and run `npx tsx temp.ts`
    Expected: Prints D3 version, no errors
    Evidence: .sisyphus/evidence/task-3-d3-import.txt
  ```

  **Commit**: YES | Message: `chore(deps): add d3 and @types/d3 for graph rendering migration` | Files: `dashboard/frontend/package.json`, `dashboard/frontend/package-lock.json`

- [x] 4. Create Deterministic Test Fixtures

  **What to do**: Create JSON fixture files in `dashboard/frontend/src/__fixtures__/` for graph data at different sizes. Fixtures must have pre-computed overlay indicators matching the new backend format. Names: `graph-empty.json`, `graph-3nodes.json`, `graph-500nodes.json`, `graph-paginated.json` (2 pages of 250+250). Also create a node/edge fixture generator script if needed for the 500-node fixture.

  **Must NOT do**: Do NOT include real API keys or sensitive data. Do NOT use live database for fixture generation. Do NOT create fixtures that don't match the new overlay schema from Task 1.

  **Recommended Agent Profile**:
  - Category: `quick` — Reason: JSON data generation, straightforward
  - Skills: `[]`
  - Omitted: all — simple data generation

  **Parallelization**: Can Parallel: YES | Wave 1 | Blocks: Tasks 5, 17 | Blocked By: Task 1 (types)

  **References**:
  - Pattern: `dashboard/frontend/src/components/GraphViewer.test.tsx:54-80` — existing test payload pattern
  - Types: `dashboard/frontend/src/types/index.ts` — GraphNode, GraphEdge, GraphOverlayIndicators (from Task 1)
  - Pattern: `dashboard/frontend/src/types/index.ts:592-660` — full type definitions

  **Acceptance Criteria** (agent-executable only):
  - [ ] `graph-empty.json` has `{ nodes: [], edges: [], stats: {...}, pagination: {...} }`
  - [ ] `graph-3nodes.json` has 3 nodes with varied overlay states (promoted, rejected, pending)
  - [ ] `graph-500nodes.json` has 500 nodes and ~750 edges with valid overlay fields
  - [ ] `graph-paginated.json` has `{ page1: {...}, page2: {...} }` with `next_cursor` linking them
  - [ ] All fixtures validate against TypeScript types (can be imported and assigned to `GraphData` type)
  - [ ] Edge fixtures include self-loops and parallel edges (at least 2 pairs of nodes with 2+ edges between them)

  **QA Scenarios** (MANDATORY):
  ```
  Scenario: Fixtures validate against TypeScript types
    Tool: Bash
    Steps: Create a small vitest test that imports each fixture and assigns to `GraphData` type
    Expected: Test passes, TypeScript accepts the assignment
    Evidence: .sisyphus/evidence/task-4-fixture-validation.txt
  ```

  **Commit**: YES | Message: `test(fixtures): add deterministic graph data fixtures for D3 migration tests` | Files: `dashboard/frontend/src/__fixtures__/*`

- [x] 5. Build Core D3 Force Simulation Renderer

  **What to do**: Create `dashboard/frontend/src/components/D3GraphViewer.tsx` — the main replacement component. Implement:
  1. React component shell with `useRef<SVGSVGElement>` and `useEffect` for D3 imperative rendering
  2. `renderGraph()` function that creates `d3.forceSimulation()` with nodes/edges
  3. Force layout: `forceLink`, `forceManyBody` (charge), `forceCenter`, `forceCollide`, `forceX`/`forceY` (gentle centering)
  4. SVG output: `<circle>` for nodes, `<path>` for edges, `<text>` for labels
  5. D3 data binding pattern (`selectAll().data().enter().append()`)
  6. Color mapping via existing `ENTITY_COLORS` / `getNodeColor` / `getRelationColor`
  7. Node sizing via `sizingAttribute="mentions"` (scale mentions count to circle radius)
  8. Fixed simulation tick limit (300) for deterministic initial layout
  9. Cleanup: `simulation.stop()` on unmount, remove listeners
  10. Render loading/empty/error states from existing patterns

  This task creates the MINIMAL renderer — no zoom, no drag, no click, no filters yet (those come in tasks 6-10). Just renders the graph statically.

  **Must NOT do**: Do NOT import reagraph or reakeys. Do NOT implement zoom/drag/click here. Do NOT copy MiroFish code verbatim (inspiration only). Do NOT use `<canvas>` or WebGL. Do NOT compute `overlaySummary()` on the frontend — use `node.overlay` and `edge.overlay` from the API.

  **Recommended Agent Profile**:
  - Category: `unspecified-high` — Reason: Complex D3 + React integration, requires deep D3 knowledge
  - Skills: `[]`
  - Omitted: `playwright` — no browser interaction needed (tested in Task 17)

  **Parallelization**: Can Parallel: NO | Wave 2 | Blocks: Tasks 6-15 | Blocked By: Tasks 2, 3, 4

  **References**:
  - Pattern: `dashboard/frontend/src/components/GraphViewer.tsx:131-278` — color mapping, ENTITY_COLORS, theme (extract and reuse)
  - Pattern: `/mnt/nvme1tb/repos/MiroFish/frontend/src/components/GraphPanel.vue:314-770` — D3 force simulation pattern (INSPIRATION ONLY, no copying)
  - Types: `dashboard/frontend/src/types/index.ts` — GraphNode, GraphEdge, GraphData, GraphOverlayIndicators
  - API: `dashboard/frontend/src/hooks/useApi.ts:1411-1452` — useGraph hook
  - Test: `dashboard/frontend/src/components/GraphViewer.test.tsx:54-80` — existing test payload structure

  **Acceptance Criteria** (agent-executable only):
  - [ ] Component renders an `<svg>` element with `data-testid="graph-svg"`
  - [ ] 3-node fixture renders 3 `<circle>` elements (nodes) and connecting `<path>` elements (edges)
  - [ ] 500-node fixture renders 500 nodes + edges within <5 seconds
  - [ ] Node circles use correct colors based on `node.type` via `getNodeColor()`
  - [ ] Edge paths connect correct source→target nodes
  - [ ] Node labels render as `<text>` elements (truncated at 20 chars)
  - [ ] Simulation stops after 300 ticks (nodes stop moving)
  - [ ] Component unmount calls `simulation.stop()` (no memory leak)
  - [ ] Empty fixture renders "No graph data" message (existing pattern from GraphViewer.tsx:3100-3133)
  - [ ] Loading state shows spinner when `loading` prop is true
  - [ ] Error state shows error message when `error` prop is set

  **QA Scenarios** (MANDATORY):
  ```
  Scenario: Static rendering — 3-node graph renders correctly
    Tool: vitest (jsdom)
    Steps: Mount <D3GraphViewer> with graph-3nodes.json fixture, wait for simulation end (animation: false, tick count: 300)
    Expected: 3 <circle> elements with correct fill colors, 2+ <path> elements, node labels present
    Evidence: .sisyphus/evidence/task-5-3node-render.txt (vitest output)

  Scenario: 500-node performance — renders without timeout
    Tool: vitest (jsdom)
    Steps: Mount <D3GraphViewer> with graph-500nodes.json, measure render time
    Expected: Simulation completes (300 ticks) within 5000ms, no "timeout" errors
    Evidence: .sisyphus/evidence/task-5-perf-500.txt

  Scenario: Empty graph shows placeholder
    Tool: vitest (jsdom)
    Steps: Mount <D3GraphViewer> with graph-empty.json
    Expected: Text "No graph data" or similar placeholder visible, no SVG nodes rendered
    Evidence: .sisyphus/evidence/task-5-empty-render.txt
  ```

  **Commit**: YES | Message: `feat(graph): add D3 force simulation renderer replacing reagraph` | Files: `dashboard/frontend/src/components/D3GraphViewer.tsx`

- [x] 6. Implement Zoom and Pan (d3.zoom)

  **What to do**: Add `d3.zoom()` to the SVG element in D3GraphViewer.tsx. Configure `scaleExtent([0.1, 4])` (matching MiroFish). Apply transform to the `<g>` container that holds all nodes/edges. Wire up scroll-wheel zoom and drag-to-pan. Add zoom control buttons (zoom in, zoom out, fit to view, center) via imperative ref methods.

  **Must NOT do**: Do NOT use reagraph's camera modes. Do NOT implement rotate or orbit. Do NOT allow zoom below 0.1 or above 4.0 scale.

  **Recommended Agent Profile**:
  - Category: `unspecified-high` — Reason: D3 zoom integration with React refs requires careful state management
  - Skills: `[]`
  - Omitted: `playwright` — tested in Task 17

  **Parallelization**: Can Parallel: YES (with Tasks 7, 8) | Wave 2 | Blocks: Task 17 | Blocked By: Task 5

  **References**:
  - Pattern: `/mnt/nvme1tb/repos/MiroFish/frontend/src/components/GraphPanel.vue:478-480` — d3.zoom() pattern
  - Pattern: `dashboard/frontend/src/components/GraphViewer.tsx:2649-2753` — existing zoom control buttons UI
  - D3 docs: `d3.zoom()` API reference

  **Acceptance Criteria** (agent-executable only):
  - [ ] Scroll wheel zooms in/out within scale extent [0.1, 4.0]
  - [ ] Drag on empty canvas area pans the view
  - [ ] Zoom In button calls imperative zoom-in method (existing UI button from GraphViewer.tsx:2690)
  - [ ] Zoom Out button calls imperative zoom-out method
  - [ ] Fit to View button zooms/pans to show all nodes
  - [ ] Center button centers the graph
  - [ ] Zoom/pan is smooth (no jank) on 500-node graph
  - [ ] Double-click on canvas resets zoom (optional, match existing behavior)

  **QA Scenarios** (MANDATORY):
  ```
  Scenario: Zoom in/out via scroll wheel
    Tool: Playwright (headless chromium)
    Steps: Load D3GraphViewer with 3-node fixture, dispatch wheel event with deltaY, verify scale changed
    Expected: Nodes appear larger/smaller, scale stays within [0.1, 4.0]
    Evidence: .sisyphus/evidence/task-6-zoom-wheel.png

  Scenario: Pan via drag
    Tool: Playwright
    Steps: Load graph, mousedown on empty area, mousemove 200px right, mouseup
    Expected: Graph translates right, nodes shift position
    Evidence: .sisyphus/evidence/task-6-pan-drag.png

  Scenario: Fit to view
    Tool: Playwright
    Steps: Load 500-node graph, zoom in deeply, click "Fit to View" button
    Expected: All nodes visible within viewport
    Evidence: .sisyphus/evidence/task-6-fit-view.png
  ```

  **Commit**: YES | Message: `feat(graph): add D3 zoom/pan with control buttons` | Files: `dashboard/frontend/src/components/D3GraphViewer.tsx`

- [x] 7. Implement Node Drag (d3.drag)

  **What to do**: Add `d3.drag()` behavior to node circles. On drag start: fix node position (`d.fx = d.x, d.fy = d.y`) and raise simulation alpha. On drag: update fixed position. On drag end: release fixed position (`d.fx = null, d.fy = null`) and lower alpha. The existing settings toggle for `draggable` must be wired to enable/disable drag.

  **Must NOT do**: Do NOT allow dragging when `settings.draggable` is false. Do NOT allow dragging during simulation warmup (first 300 ticks).

  **Recommended Agent Profile**:
  - Category: `unspecified-high` — Reason: D3 drag with React state + simulation interaction requires careful event handling
  - Skills: `[]`

  **Parallelization**: Can Parallel: YES (with Tasks 6, 8) | Wave 2 | Blocks: Task 17 | Blocked By: Task 5

  **References**:
  - Pattern: `/mnt/nvme1tb/repos/MiroFish/frontend/src/components/GraphPanel.vue:648-683` — d3.drag() pattern
  - Pattern: `dashboard/frontend/src/components/GraphViewer.tsx:80` — existing `draggable` setting

  **Acceptance Criteria** (agent-executable only):
  - [ ] Dragging a node moves it and connected edges follow
  - [ ] Node stays at drop position after release
  - [ ] When `draggable=false`, nodes cannot be dragged
  - [ ] Drag does not trigger click/selection
  - [ ] Other nodes adjust slightly via force simulation after drop

  **QA Scenarios** (MANDATORY):
  ```
  Scenario: Drag node to new position
    Tool: Playwright
    Steps: Load 3-node graph, mousedown on a node circle, mousemove 100px, mouseup
    Expected: Node moves 100px from original position, connected edges follow
    Evidence: .sisyphus/evidence/task-7-drag-node.png

  Scenario: Drag disabled when setting is off
    Tool: Playwright
    Steps: Toggle draggable to off in settings, attempt to drag a node
    Expected: Node does not move, cursor shows not-allowed
    Evidence: .sisyphus/evidence/task-7-drag-disabled.png
  ```

  **Commit**: YES | Message: `feat(graph): add D3 node drag with draggable setting` | Files: `dashboard/frontend/src/components/D3GraphViewer.tsx`

- [x] 8. Implement Click Selection + Detail Panel Integration

  **What to do**: Add click handlers to node circles and edge paths. On node click: highlight node + connected edges, open detail panel with entity details from `getEntityDetails()`. On edge click: highlight edge, open detail panel with edge info. On canvas click: clear selection. Detail panel reuses the overlay indicators from `node.overlay` / `edge.overlay` (pre-computed by backend). Wire up context menu (right-click) with "View Details", "Center", "Focus" options.

  **Must NOT do**: Do NOT call `overlaySummary()` on the frontend. Use `node.overlay` and `edge.overlay` directly. Do NOT break the existing detail panel UI pattern (overlay badges, metrics grid, links).

  **Recommended Agent Profile**:
  - Category: `unspecified-high` — Reason: Complex state management for selection + detail panel + context menu + API call
  - Skills: `[]`

  **Parallelization**: Can Parallel: YES (with Tasks 6, 7) | Wave 2 | Blocks: Task 17 | Blocked By: Task 5

  **References**:
  - Pattern: `dashboard/frontend/src/components/GraphViewer.tsx:1300-1692` — existing DetailPanel component (extract and reuse)
  - Pattern: `dashboard/frontend/src/components/GraphViewer.tsx:2083-2114` — existing selection logic via useSelection
  - Pattern: `dashboard/frontend/src/components/GraphViewer.tsx:2952-2990` — RadialMenu context menu
  - API: `dashboard/frontend/src/hooks/useApi.ts:1434-1444` — getEntityDetails

  **Acceptance Criteria** (agent-executable only):
  - [ ] Clicking a node highlights it (different stroke color/width)
  - [ ] Clicking a node opens detail panel with entity name, type badge, overlay indicators
  - [ ] Connected edges highlight when node is selected
  - [ ] Clicking an edge opens detail panel with source→type→target info
  - [ ] Clicking canvas clears selection and closes detail panel
  - [ ] Right-click shows context menu with "View Details", "Center", "Focus"
  - [ ] "View Details" loads entity details from /v1/graphs/entities/{id}
  - [ ] Detail panel shows loading spinner while fetching entity details
  - [ ] Detail panel close button clears selection

  **QA Scenarios** (MANDATORY):
  ```
  Scenario: Node click opens detail panel
    Tool: Playwright
    Steps: Load 3-node graph with overlays, click on a node circle
    Expected: Detail panel appears showing node name, type badge, overlay indicator badges (e.g., "Review: promoted")
    Evidence: .sisyphus/evidence/task-8-node-click-detail.png

  Scenario: Edge click opens edge detail
    Tool: Playwright
    Steps: Click on an edge path (or its label)
    Expected: Detail panel shows edge relation info (source name → type → target name)
    Evidence: .sisyphus/evidence/task-8-edge-click-detail.png

  Scenario: Canvas click clears selection
    Tool: Playwright
    Steps: Click a node (detail opens), then click empty canvas area
    Expected: Detail panel closes, node un-highlights, connected edges un-highlight
    Evidence: .sisyphus/evidence/task-8-clear-selection.png
  ```

  **Commit**: YES | Message: `feat(graph): add click selection, detail panel, and context menu` | Files: `dashboard/frontend/src/components/D3GraphViewer.tsx`

- [x] 9. Integrate Search + Type Filter

  **What to do**: Wire up the existing search input and type filter dropdown to the D3 graph. On search: highlight matching nodes (by name substring match), dim non-matching nodes/edges. On type filter change: show only nodes of selected type, hide others. Use D3's `style('display', ...)` or `style('opacity', ...)` for show/hide rather than removing DOM elements (preserves simulation state).

  **Must NOT do**: Do NOT re-run simulation on filter change — just toggle visibility. Do NOT remove filtered-out nodes from the DOM.

  **Recommended Agent Profile**:
  - Category: `quick` — Reason: Simple filter logic — toggle CSS visibility on existing D3 selections
  - Skills: `[]`

  **Parallelization**: Can Parallel: YES (with Tasks 10, 11) | Wave 3 | Blocks: Task 17 | Blocked By: Task 5

  **References**:
  - Pattern: `dashboard/frontend/src/components/GraphViewer.tsx:2406-2462` — existing search input + type filter dropdown UI
  - Pattern: `dashboard/frontend/src/components/GraphViewer.tsx:658-687` — toReagraphNodes() filter logic

  **Acceptance Criteria** (agent-executable only):
  - [ ] Typing in search input highlights matching nodes (opacity 1.0) and dims non-matching (opacity 0.15)
  - [ ] Search is case-insensitive substring match on node name
  - [ ] Clearing search restores all nodes to full visibility
  - [ ] Type filter dropdown shows all entity types from graph data
  - [ ] Selecting a type filters to show only nodes of that type
  - [ ] Selecting "All Types" restores all nodes

  **QA Scenarios** (MANDATORY):
  ```
  Scenario: Search highlights matching node
    Tool: Playwright
    Steps: Load 3-node graph, type "Promoted" in search input
    Expected: Only node with name containing "Promoted" is at full opacity, others dimmed
    Evidence: .sisyphus/evidence/task-9-search-highlight.png

  Scenario: Type filter shows only selected type
    Tool: Playwright
    Steps: Load graph with mixed types (PERSON + CONCEPT), select "PERSON" from type filter
    Expected: Only PERSON nodes visible, CONCEPT nodes hidden
    Evidence: .sisyphus/evidence/task-9-type-filter.png
  ```

  **Commit**: YES | Message: `feat(graph): add search and type filter to D3 graph` | Files: `dashboard/frontend/src/components/D3GraphViewer.tsx`

- [x] 10. Integrate Overlay Filter System

  **What to do**: Wire up the 5 overlay filter dropdowns (review status, claim status, source type, relation type, temporal validity) to filter nodes/edges based on their pre-computed `overlay` fields. Backend filters reduce the dataset; these filters further refine the visible set. Also wire the backend entity/relation type filters and vault_id input. Add "Obsidian Links" and "Obsidian Embeds" quick-filter buttons. Add "Clear Filters" buttons.

  **Must NOT do**: Do NOT re-fetch from backend on every overlay filter change (client-side refinement is fine since overlay data is pre-computed). Do NOT lose the backend filter params when toggling overlay filters.

  **Recommended Agent Profile**:
  - Category: `unspecified-high` — Reason: Multiple interconnected filter states with backend + frontend filtering layers
  - Skills: `[]`

  **Parallelization**: Can Parallel: YES (with Tasks 9, 11) | Wave 3 | Blocks: Task 17 | Blocked By: Tasks 5, 2

  **References**:
  - Pattern: `dashboard/frontend/src/components/GraphViewer.tsx:2464-2606` — existing filter dropdowns and quick-filter buttons
  - Pattern: `dashboard/frontend/src/components/GraphViewer.tsx:454-472` — matchesOverlayFilters / overlayFilterOptions logic
  - Types: `dashboard/frontend/src/types/index.ts` — GraphOverlayIndicators (from Task 1)

  **Acceptance Criteria** (agent-executable only):
  - [ ] Selecting a review status filters to show only nodes/edges with that overlay.reviewStatus
  - [ ] Selecting a claim status filters correctly
  - [ ] Selecting a source type filters correctly
  - [ ] Selecting a relation type filters correctly (edges only)
  - [ ] Selecting a temporal validity filters correctly
  - [ ] Multiple overlay filters combine with AND logic
  - [ ] Backend entity type filter triggers a re-fetch with new query params
  - [ ] Backend relation type filter triggers a re-fetch
  - [ ] Vault ID input triggers a re-fetch
  - [ ] "Obsidian Links" quick-filter sets entity_type=obsidian_note, relation_type=obsidian_links_to and re-fetches
  - [ ] "Obsidian Embeds" quick-filter similar
  - [ ] "Clear Graph Filters" resets backend filters and re-fetches
  - [ ] "Clear Overlay Filters" resets overlay dropdowns to "All" without re-fetch

  **QA Scenarios** (MANDATORY):
  ```
  Scenario: Overlay filter narrows visible set
    Tool: Playwright
    Steps: Load graph with mixed review statuses, select "promoted" from review status dropdown
    Expected: Only promoted nodes visible, rejected/pending nodes hidden
    Evidence: .sisyphus/evidence/task-10-overlay-filter.png

  Scenario: Backend filter triggers data refresh
    Tool: Playwright
    Steps: Select "PERSON" from backend entity filter dropdown
    Expected: Graph re-fetches, only PERSON nodes appear, stats counter updates
    Evidence: .sisyphus/evidence/task-10-backend-filter.png
  ```

  **Commit**: YES | Message: `feat(graph): integrate overlay and backend filter system with D3 graph` | Files: `dashboard/frontend/src/components/D3GraphViewer.tsx`

- [x] 11. Implement Legend Component

  **What to do**: Add entity type legend and relation type legend to the D3 graph. Clicking a legend item sets the type filter for that type (matching existing behavior). Legend items show colored dots and type names. Use existing `entityLegendTypes` and `relationLegendTypes` computed values.

  **Must NOT do**: Do NOT change the legend visual design. Keep existing layout (entity types row + relation types row).

  **Recommended Agent Profile**:
  - Category: `quick` — Reason: Simple UI component, reuses existing data and patterns
  - Skills: `[]`

  **Parallelization**: Can Parallel: YES (with Tasks 9, 10) | Wave 3 | Blocks: Task 17 | Blocked By: Task 5

  **References**:
  - Pattern: `dashboard/frontend/src/components/GraphViewer.tsx:2769-2855` — existing legend component
  - Pattern: `dashboard/frontend/src/components/GraphViewer.tsx:2262-2272` — entityLegendTypes / relationLegendTypes computation

  **Acceptance Criteria** (agent-executable only):
  - [ ] Entity legend shows all unique entity types with colored dots
  - [ ] Relation legend shows all unique relation types with colored chips
  - [ ] Clicking an entity legend item sets that type as the active filter
  - [ ] Clicking an already-active legend item clears the filter (sets to "all")
  - [ ] Legend updates when graph data changes (re-fetch with different filters)

  **QA Scenarios** (MANDATORY):
  ```
  Scenario: Legend click filters graph
    Tool: Playwright
    Steps: Load multi-type graph, click "PERSON" in entity legend
    Expected: Filter dropdown shows "PERSON", only PERSON nodes visible
    Evidence: .sisyphus/evidence/task-11-legend-filter.png
  ```

  **Commit**: YES | Message: `feat(graph): add entity and relation legend to D3 graph` | Files: `dashboard/frontend/src/components/D3GraphViewer.tsx`

- [x] 12. Implement Settings Panel (Adapted for D3)

  **What to do**: Recreate the settings panel for D3 parameters. The settings panel from GraphViewer.tsx (lines 800-1294) must be adapted:
  - **Layout**: Keep layout type selector but remove 3D options (forceDirected3d). Options: `forceDirected2d`, `circular2d`, `nooverlap`, `forceatlas2`. Layout change re-runs simulation with new forces.
  - **Link Distance**: Maps to `forceLink.distance()`. Slider 30-500.
  - **Node Repulsion**: Maps to `forceManyBody.strength()`. Slider -1000 to -10.
  - **Force Charge**: Additional charge force or combined with repulsion. Slider -1000 to -10.
  - **Clustering**: Maps to `forceX`/`forceY` grouped by cluster attribute. Toggle.
  - **Node Sizing**: `sizingType` (default/pagerank/centrality/attribute), `defaultNodeSize`, `minNodeSize`, `maxNodeSize` — maps to circle `r` attribute scaling.
  - **Edges**: `edgeInterpolation` (linear/curved), `showArrows`, `aggregateEdges`.
  - **Display**: `labelType` (auto/all/nodes/edges/none), `animated` (toggle simulation warmup animation), `lassoType` (none/node/all — implement as D3 brush selection).

  Layout parameter changes must re-run simulation (NOT unmount/remount — just stop and restart simulation with new parameters).

  **Must NOT do**: Do NOT unmount/remount the SVG on settings change. Do NOT include 3D-related settings (cameraMode: rotate/orbit). Do NOT keep the `triggerRelayout` unmount pattern.

  **Recommended Agent Profile**:
  - Category: `unspecified-high` — Reason: Complex settings panel with D3 force parameter mapping
  - Skills: `[]`

  **Parallelization**: Can Parallel: NO | Wave 3 | Blocks: Task 13, 17 | Blocked By: Task 5

  **References**:
  - Pattern: `dashboard/frontend/src/components/GraphViewer.tsx:68-1294` — full existing settings panel + settings state
  - Pattern: `dashboard/frontend/src/components/GraphViewer.tsx:1974-1998` — handleSettingChange with debounce
  - D3 docs: `d3.forceSimulation().force()` for parameter updates

  **Acceptance Criteria** (agent-executable only):
  - [ ] Settings panel opens/closes via gear icon button (same position as existing)
  - [ ] Layout type change re-runs simulation with new algorithm (e.g., circular2d arranges nodes in circle)
  - [ ] Link distance slider updates edge lengths in real-time (debounced 600ms)
  - [ ] Node repulsion slider updates force strength
  - [ ] Clustering toggle groups nodes by type
  - [ ] Node sizing changes update circle radii
  - [ ] Edge interpolation toggle switches between straight and curved paths
  - [ ] Show arrows toggle adds/removes arrowhead markers on edge paths
  - [ ] Label type selector shows/hides node labels, edge labels, or both
  - [ ] Animated toggle enables/disables smooth transitions during simulation
  - [ ] Lasso selection (node mode) allows drag-selecting multiple nodes
  - [ ] "Reset to Defaults" restores all settings to DEFAULT_SETTINGS values
  - [ ] Settings changes do NOT destroy/recreate the SVG element

  **QA Scenarios** (MANDATORY):
  ```
  Scenario: Change layout type
    Tool: Playwright
    Steps: Open settings panel, change layout from "forceDirected2d" to "circular2d"
    Expected: Nodes rearrange into circular layout, simulation runs and settles
    Evidence: .sisyphus/evidence/task-12-layout-change.png

  Scenario: Change link distance
    Tool: Playwright
    Steps: Move link distance slider to 300
    Expected: Edges become longer, nodes spread apart after simulation settles
    Evidence: .sisyphus/evidence/task-12-link-distance.png

  Scenario: Toggle edge labels
    Tool: Playwright
    Steps: Change label type to "none"
    Expected: All node and edge text labels disappear
    Evidence: .sisyphus/evidence/task-12-labels-none.png
  ```

  **Commit**: YES | Message: `feat(graph): add settings panel adapted for D3 parameters` | Files: `dashboard/frontend/src/components/D3GraphViewer.tsx`

- [x] 13. Implement Progressive Loading (Cursor Pagination)

  **What to do**: Add progressive loading using the backend's cursor pagination from Task 2. Initial load fetches 500 nodes/edges. When user scrolls to the bottom of the graph container (or clicks a "Load More" button), fetch the next page via `cursor` param and append new nodes/edges to the existing simulation. Update `nodeCount`/`edgeCount` stats. Handle loading state during fetch. Handle "no more data" state.

  **Must NOT do**: Do NOT re-fetch page 1 when loading page 2. Do NOT reset the simulation on each page load (just add new nodes). Do NOT stream — use discrete page fetches.

  **Recommended Agent Profile**:
  - Category: `unspecified-high` — Reason: Complex state merging + simulation update + scroll detection + abort handling
  - Skills: `[]`

  **Parallelization**: Can Parallel: NO | Wave 3 | Blocks: Task 17 | Blocked By: Tasks 5, 2, 12

  **References**:
  - API: `dashboard/frontend/src/hooks/useApi.ts:1411-1452` — useGraph hook (extend with cursor param)
  - Types: `dashboard/frontend/src/types/index.ts` — GraphPagination (from Task 1)
  - Pattern: `dashboard/frontend/src/components/GraphViewer.tsx:2010-2027` — existing loadGraph function

  **Acceptance Criteria** (agent-executable only):
  - [ ] Initial load fetches max 500 nodes/edges with `limit=500`
  - [ ] "Load More" button appears if `pagination.has_more` is true
  - [ ] Clicking "Load More" fetches next page using `cursor` from pagination response
  - [ ] New nodes/edges merge into existing simulation without full reset
  - [ ] `nodeCount` / `edgeCount` stats update to reflect total loaded
  - [ ] Loading spinner shows during fetch
  - [ ] "Load More" button shows "Loading..." during fetch
  - [ ] When `has_more` is false, "Load More" shows "All loaded" (disabled)
  - [ ] Changing filters resets pagination (re-fetch from page 1)
  - [ ] If fetch fails, error banner appears, pagination state preserved

  **QA Scenarios** (MANDATORY):
  ```
  Scenario: Load more appends nodes
    Tool: Playwright
    Steps: Load initial graph (500 nodes), verify node count = 500, click "Load More"
    Expected: Node count increases (e.g., to 1000), new nodes appear in graph
    Evidence: .sisyphus/evidence/task-13-load-more.png

  Scenario: Filter change resets pagination
    Tool: Playwright
    Steps: Load graph, click "Load More" to get page 2, change type filter to "PERSON"
    Expected: Graph re-fetches page 1 with new filter, node count reflects filtered total
    Evidence: .sisyphus/evidence/task-13-filter-reset.png

  Scenario: Fetch error shows banner
    Tool: Playwright (mocked)
    Steps: Mock fetch to return 500 error, click "Load More"
    Expected: Error banner appears, graph retains previous state, "Load More" is re-enabled
    Evidence: .sisyphus/evidence/task-13-error-banner.png
  ```

  **Commit**: YES | Message: `feat(graph): add cursor-based progressive loading to D3 graph` | Files: `dashboard/frontend/src/components/D3GraphViewer.tsx`, `dashboard/frontend/src/hooks/useApi.ts`

- [x] 14. Implement Keyboard Shortcuts (Custom Hook)

  **What to do**: Replace `reakeys` (`useHotkeys`) with a custom `useGraphHotkeys` hook that listens for the same keyboard shortcuts: `mod+shift+I` (zoom in), `mod+shift+O` (zoom out), `mod+shift+F` (fit view), `mod+shift+C` (center), `mod+shift+E` (export PNG). Implement via `useEffect` with `keydown` event listener. Show shortcut hints in button titles (matching existing).

  **Must NOT do**: Do NOT import reakeys. Do NOT change the shortcut key combinations.

  **Recommended Agent Profile**:
  - Category: `quick` — Reason: Simple keydown listener hook, ~30 lines of code
  - Skills: `[]`

  **Parallelization**: Can Parallel: YES (with Task 15) | Wave 4 | Blocks: Task 17 | Blocked By: Task 5

  **References**:
  - Pattern: `dashboard/frontend/src/components/GraphViewer.tsx:2173-2204` — existing useHotkeys config
  - Pattern: `dashboard/frontend/src/components/GraphViewer.tsx:2149-2167` — zoom/fit/center/export callbacks

  **Acceptance Criteria** (agent-executable only):
  - [ ] `Ctrl+Shift+I` zooms in (Cmd+Shift+I on Mac)
  - [ ] `Ctrl+Shift+O` zooms out
  - [ ] `Ctrl+Shift+F` fits all nodes in view
  - [ ] `Ctrl+Shift+C` centers graph
  - [ ] `Ctrl+Shift+E` triggers PNG export
  - [ ] Shortcuts do NOT fire when focus is in input/textarea elements
  - [ ] Button tooltips show correct shortcut hints

  **QA Scenarios** (MANDATORY):
  ```
  Scenario: Keyboard shortcut zooms in
    Tool: Playwright
    Steps: Load graph, press Ctrl+Shift+I (or Meta+Shift+I on Mac)
    Expected: Graph scale increases, nodes appear larger
    Evidence: .sisyphus/evidence/task-14-shortcut-zoom.png
  ```

  **Commit**: YES | Message: `feat(graph): add custom useGraphHotkeys hook replacing reakeys` | Files: `dashboard/frontend/src/components/D3GraphViewer.tsx`

- [x] 15. Implement PNG Export from SVG

  **What to do**: Replace reagraph's `exportCanvas()` with SVG-to-PNG export. Serialize the SVG element to a string, render it into a `<canvas>` via `foreignObject` or direct drawing, then export as PNG via `canvas.toDataURL()`. Trigger download using the existing button pattern. The export must include the current zoom/pan state.

  **Must NOT do**: Do NOT use reagraph's exportCanvas. Do NOT export a blank/empty PNG. Do NOT require server-side rendering for export.

  **Recommended Agent Profile**:
  - Category: `quick` — Reason: Well-known SVG-to-PNG pattern, ~20 lines
  - Skills: `[]`

  **Parallelization**: Can Parallel: YES (with Task 14) | Wave 4 | Blocks: Task 17 | Blocked By: Task 5

  **References**:
  - Pattern: `dashboard/frontend/src/components/GraphViewer.tsx:2159-2167` — existing exportCanvas callback
  - Pattern: `dashboard/frontend/src/components/GraphViewer.tsx:2734-2752` — Export button UI

  **Acceptance Criteria** (agent-executable only):
  - [ ] Clicking Export button downloads a `.png` file
  - [ ] PNG contains visible graph elements (nodes, edges, labels)
  - [ ] PNG dimensions match the SVG viewport (or reasonable default like 1920x1080)
  - [ ] Export works with graph zoomed in/out (captures current view)
  - [ ] Export button shows tooltip "Export as PNG (Ctrl+Shift+E)"

  **QA Scenarios** (MANDATORY):
  ```
  Scenario: Export PNG downloads valid image
    Tool: Playwright
    Steps: Load 3-node graph, click Export button, wait for download
    Expected: Downloaded file is a valid PNG, >1KB, contains graph elements
    Evidence: .sisyphus/evidence/task-15-export.png (the downloaded file)
  ```

  **Commit**: YES | Message: `feat(graph): add SVG-to-PNG export replacing reagraph exportCanvas` | Files: `dashboard/frontend/src/components/D3GraphViewer.tsx`

- [x] 16. Remove reagraph and reakeys Dependencies

  **What to do**: After all features are verified working in D3GraphViewer, remove `reagraph` and `reakeys` from `package.json`. Run `npm uninstall reagraph reakeys`. Delete the old `GraphViewer.tsx` (or rename to `.bak`). Update any imports in `App.tsx` or routing to point to the new `D3GraphViewer`. Remove the mock imports from `GraphViewer.test.tsx` (which will be replaced by Task 17).

  **Must NOT do**: Do NOT remove reagraph/reakeys before all D3 features pass E2E tests. Do NOT delete GraphViewer.test.tsx yet — it serves as reference for the E2E tests in Task 17.

  **Recommended Agent Profile**:
  - Category: `quick` — Reason: Simple dependency removal + import updates
  - Skills: `[]`

  **Parallelization**: Can Parallel: NO | Wave 4 | Blocks: F1-F4 | Blocked By: Tasks 6-15 (all features done)

  **References**:
  - Package: `dashboard/frontend/package.json:21-22` — deps to remove
  - Import: `dashboard/frontend/src/App.tsx` — check for GraphViewer import
  - Import: `dashboard/frontend/src/components/GraphViewer.tsx:1-14` — reagraph/reakeys imports (to confirm removal)
  - Verification: `grep -r "reagraph\|reakeys" dashboard/frontend/src/` must return nothing

  **Acceptance Criteria** (agent-executable only):
  - [ ] `npm uninstall reagraph reakeys` succeeds
  - [ ] `reagraph` and `reakeys` no longer appear in `package.json`
  - [ ] `grep -r "reagraph\|reakeys" dashboard/frontend/src/` returns zero matches
  - [ ] `npm run build` succeeds without reagraph/reakeys
  - [ ] App.tsx imports from `./components/D3GraphViewer` (or old file renamed)
  - [ ] `npm run dev` starts without errors
  - [ ] `npx tsc --noEmit` passes

  **QA Scenarios** (MANDATORY):
  ```
  Scenario: Build succeeds after dependency removal
    Tool: Bash
    Steps: Run `npm run build` in dashboard/frontend
    Expected: Build completes with zero errors
    Evidence: .sisyphus/evidence/task-16-build-success.txt

  Scenario: No reagraph/reakeys imports remain
    Tool: Bash
    Steps: Run `grep -r "reagraph\|reakeys" dashboard/frontend/src/`
    Expected: No output (zero matches)
    Evidence: .sisyphus/evidence/task-16-no-imports.txt
  ```

  **Commit**: YES | Message: `chore(deps): remove reagraph and reakeys, switch to D3GraphViewer` | Files: `dashboard/frontend/package.json`, `dashboard/frontend/package-lock.json`, `dashboard/frontend/src/components/GraphViewer.tsx`, `dashboard/frontend/src/App.tsx`

- [x] 17. Create E2E Test Suite (Playwright)

  **What to do**: Create a comprehensive Playwright E2E test file `dashboard/frontend/e2e/d3-graph-viewer.spec.ts`. Tests cover:
  1. Graph renders with 3-node fixture (nodes, edges, labels visible)
  2. 500-node graph renders without timeout
  3. Zoom in/out via scroll wheel and buttons
  4. Pan via drag on empty canvas
  5. Node drag repositions node
  6. Node click opens detail panel with overlay indicators
  7. Edge click opens edge detail
  8. Canvas click clears selection
  9. Search filters and highlights nodes
  10. Type filter shows correct subset
  11. Overlay filters (review status, claim status, etc.)
  12. Legend click sets filter
  13. Settings panel: layout change, link distance change, toggle edge labels
  14. Progressive loading: "Load More" appends nodes
  15. PNG export downloads valid file
  16. Keyboard shortcuts work
  17. Empty graph shows placeholder
  18. Error state shows error message
  19. Loading state shows spinner
  20. Context menu works (right-click)

  Use the deterministic fixtures from Task 4. Mock the API responses using Playwright's `page.route()` to intercept `/v1/graphs*` and `/v1/graphs/entities/*`.

  **Must NOT do**: Do NOT test against a live backend. All tests use mocked API responses. Do NOT test visual pixel-perfect rendering — test DOM presence and data correctness.

  **Recommended Agent Profile**:
  - Category: `unspecified-high` — Reason: 20+ E2E scenarios with Playwright, complex mocking setup
  - Skills: `[]`
  - Omitted: none — comprehensive E2E

  **Parallelization**: Can Parallel: NO | Wave 4 | Blocks: F1-F4 | Blocked By: Tasks 6-15

  **References**:
  - Test pattern: `dashboard/frontend/e2e/task34-mocked-dashboard-contract.spec.ts` — existing Playwright test with mocked API
  - Fixtures: `dashboard/frontend/src/__fixtures__/*` — graph-3nodes.json, graph-500nodes.json, graph-paginated.json, graph-empty.json

  **Acceptance Criteria** (agent-executable only):
  - [ ] `npx playwright test e2e/d3-graph-viewer.spec.ts` passes all 20 scenarios
  - [ ] Each test has a descriptive name (e.g., "should render 3-node graph with correct colors")
  - [ ] Tests use `data-testid` selectors, not CSS class selectors
  - [ ] Tests clean up after themselves (no state leakage between tests)
  - [ ] Tests run in <60 seconds total (headless)

  **QA Scenarios** (MANDATORY):
  ```
  Scenario: Full test suite passes
    Tool: Bash
    Steps: Run `npx playwright test e2e/d3-graph-viewer.spec.ts --reporter=html`
    Expected: All 20 tests pass, HTML report generated
    Evidence: .sisyphus/evidence/task-17-e2e-report.html
  ```

  **Commit**: YES | Message: `test(e2e): add comprehensive Playwright tests for D3 graph viewer` | Files: `dashboard/frontend/e2e/d3-graph-viewer.spec.ts`

## Final Verification Wave (MANDATORY — after ALL implementation tasks)
> 4 review agents run in PARALLEL. ALL must APPROVE. Present consolidated results to user and get explicit "okay" before completing.
> **Do NOT auto-proceed after verification. Wait for user's explicit approval before marking work complete.**
> **Never mark F1-F4 as checked before getting user's okay.** Rejection or user feedback -> fix -> re-run -> present again -> wait for okay.

- [x] F1. Plan Compliance Audit — oracle
  **What to verify**: Every task completed per acceptance criteria. All 17 commits present. Zero regressions in existing tests. All "Must NOT Have" guardrails respected.
  **Command**: Review git log for all 17 commit messages matching plan. Run `npm test` and `npx playwright test`. Check no reagraph/reakeys imports.

- [x] F2. Code Quality Review — unspecified-high
  **What to verify**: D3GraphViewer.tsx passes ESLint. No AI slop patterns (unnecessary comments, console.log, dead code). D3 simulation cleanup is correct. Performance benchmarks met (500-node render <5s).
  **Command**: `npm run lint -- src/components/D3GraphViewer.tsx`. Manual code review for D3/React lifecycle correctness.

- [x] F3. Real Manual QA — unspecified-high (+ Playwright)
  **What to verify**: Run the full Playwright E2E suite. Spot-check: graph renders, zoom works, drag works, detail panel opens, filters work, legends work, settings work, shortcuts work, export works, progressive loading works.
  **Command**: `npx playwright test e2e/d3-graph-viewer.spec.ts --reporter=html`

- [x] F4. Scope Fidelity Check — deep
  **What to verify**: All 27 "Must Have" feature parity items implemented. No scope creep (no new features added). All "Must NOT Have" guardrails respected. Backend API contract matches spec.
  **Command**: Cross-reference the feature parity checklist against the actual implementation. Verify no new deps beyond d3 + @types/d3.

## Commit Strategy
- **17 atomic commits**, one per task, each with a conventional commit message
- Commit order: Wave 1 (1→4), Wave 2 (5→8), Wave 3 (9→13), Wave 4 (14→17)
- Branch: create `feat/d3-graph-migration` from `main` before starting
- After all 17 commits pass verification, merge to main (do NOT squash — keep atomic history)

## Success Criteria
1. `d3` is the ONLY graph dependency in package.json
2. Zero `reagraph` or `reakeys` imports in the entire codebase
3. 500-node graph renders in <5 seconds with interactive pan/zoom at >30fps
4. All 27 feature parity items functional and passing E2E tests
5. All 17 commit messages follow conventional commit format
6. `npm run build` and `npm test` and `npx playwright test` all pass
7. Backend `ruff check` and `ruff format --check` pass
8. Frontend `npx eslint` passes on D3GraphViewer.tsx
9. Browser tab does not crash with 10K nodes loaded (via progressive loading)
10. Component unmount is clean (no memory leaks, no orphaned event listeners, no running simulations)
