# Graph Canvas Config - Learnings

## 2026-05-19T01:05 - Initialization
- Using react-force-graph-2d v1.29.1 (from frontend node_modules)
- Type definitions at dashboard/frontend/node_modules/react-force-graph-2d/dist/react-force-graph-2d.d.ts
- Key props: d3AlphaDecay, d3VelocityDecay, cooldownTicks, warmupTicks, linkWidth, linkColor, linkCurvature, linkDirectionalArrowLength, linkDirectionalArrowRelPos, linkDirectionalArrowColor, minZoom, maxZoom, enableZoomInteraction, enablePanInteraction, enableNodeDrag, backgroundColor
- CSS custom properties available: --color-bg-*, --color-text-*, --color-border, --space-*, --radius-*, --transition-slow (300ms), --shadow-lg
- CSS already has :root with dark theme variables
- Existing patterns: GraphViewer.tsx (graph rendering), ConfigPanel.tsx (config UI pattern), useApi.ts (hook patterns)

## 2026-05-19T01:05 - Task 1: types/graph.ts
- Created `dashboard/frontend/src/types/graph.ts` with:
  - `GraphConfig` interface (18 props across 5 categories: Physics, Links, Nodes, Colors, Camera)
  - `GraphPreset` type (= GraphConfig + `name` + `description`)
  - 6 preset objects with exact numeric values: forceDirected, hierarchical, circular, clustered, sparse, compact
  - `DEFAULT_PRESET = 'forceDirected'`
  - `PRESETS` map (`Record<string, GraphPreset>`) with all 6
- Verified: `npx tsc --noEmit` passes with zero errors
- Conventions: no semicolons, tabs for indentation, single quotes for strings, JSDoc on interface per task spec
- tsconfig.app.json has `verbatimModuleSyntax: true`, `erasableSyntaxOnly: true`, `strict: true`
- This file BLOCKS Tasks 2, 4, 5 (GraphViewer config integration, ConfigPanel preset selector, preset persistence)

## 2026-05-19T01:05 - Task 2: useGraphConfig.ts
- Created `dashboard/frontend/src/hooks/useGraphConfig.ts` with:
  - `loadFromStorage()` utility: reads localStorage, JSON parses, validates with `isValidConfig` (checks `alphaDecay` property exists), merges with `PRESETS[DEFAULT_PRESET]` for forward-compatibility, falls back to default on any error
  - `saveToStorage()` utility: serializes to JSON, writes to localStorage, swallows errors (quota, SSR)
  - `useGraphConfig()` hook returns `{ config, setConfig, setPreset, resetToDefaults, isLoaded }`
  - `setConfig(partial)`: merges partial into state (no side effects in setter), debounced persist via `useEffect` watching `[config, isLoaded]` with 300ms `setTimeout`
  - `setPreset(name)`: cancels pending debounce timer via `saveTimerRef`, applies preset immediately, saves synchronously
  - `resetToDefaults()`: cancels pending timer, removes localStorage key, resets state to `DEFAULT_PRESET`
  - Debounce strategy: `useRef<ReturnType<typeof setTimeout>>` for timer tracking, cleanup on unmount via `useEffect` return
  - `isLoaded` flag: set to `true` in a separate `useEffect([])` after first render (prevents debounce from firing during initial load)
- Verified: `npx tsc --noEmit` passes with zero errors
- Pattern: `useState(lazyInitializer)` for sync localStorage read, `useRef` for timer, `useEffect` for debounce + cleanup
- Style: no semicolons, tabs, single quotes, JSDoc on functions
- This file BLOCKS Tasks 4, 5 (ConfigPanel drawer, GraphViewer integration)

## 2026-05-18: Graph Config Drawer CSS

### Patterns Used
- All CSS custom properties from existing design system (--color-*, --space-*, --radius-*, --transition-*)
- No hardcoded colors - everything uses var() references
- z-index stacking: overlay=1000, drawer=1001, header/footer=1002
- Transform-based slide animation (translateX) for GPU acceleration
- Sticky header/footer with solid background to prevent content bleed-through

### Structural Classes
- `.graph-drawer-overlay` - full-screen backdrop with opacity transition
- `.graph-drawer` - fixed right panel, 380px, flex column
- `.graph-drawer-header` - sticky top, title + close button
- `.graph-drawer-content` - scrollable flex:1 area
- `.graph-drawer-section` - content grouping with uppercase title
- `.graph-drawer-param` - flex row, label + value layout
- `.graph-drawer-footer` - sticky bottom, action buttons

### Form Elements
- Range slider: 140px width, accent gradient thumb
- Number input: 70px width, centered text
- Color picker: 40x32px, no padding
- Select: dark bg with custom chevron SVG
- Toggle: 44x24px track, 16px thumb, 20px translate

### Responsive
- @media (max-width: 768px) switches drawer to 100vw

### Verification
- CSS braces balanced ✓
- All 19 required selectors present ✓
- 19/20 custom properties used ✓
- No hardcoded hex colors ✓
- 17/17 structural checks passed ✓

## 2026-05-18: GraphConfigDrawer.tsx

### Implementation
- Created `dashboard/frontend/src/components/GraphConfigDrawer.tsx` with props: `isOpen`, `onClose`, `config`, `onConfigChange`, `onPresetSelect`, `onResetToDefaults`
- Uses CSS drawer classes from `index.css`: `.graph-drawer`, `.graph-drawer-overlay`, `.graph-drawer.open`, `.graph-drawer-header`, `.graph-drawer-content`, `.graph-drawer-section`, `.graph-drawer-param`, `.graph-drawer-modified-badge`, `.graph-drawer-footer`
- 5 collapsible sections via `<details>` + `<summary>`: Physics (open by default), Links, Nodes, Colors, Camera
- All 18 parameters have working controls:
  - 13 sliders (range + number input side by side)
  - 3 color pickers
  - 4 toggles (enableNodeDrag, showLabels, enableZoom, enablePan)
- Preset dropdown with 6 options from PRESETS + "Custom" when no exact match
- Modified badge compares against `PRESETS[DEFAULT_PRESET]` — amber badge shown on changed values
- Footer has "Reset to Defaults" button calling `onResetToDefaults`
- `useCallback` used for all change handlers to avoid unnecessary re-renders
- No semicolons, tabs, single quotes throughout

### TypeScript
- `npx tsc --noEmit` passes with zero errors
- Removed unused `GraphPreset` import and `TOGGLE_KEYS` constant after cleanup
- `findMatchingPreset` iterates all presets and checks every key for exact equality

### Patterns
- Slider + number input pairing mirrors ConfigPanel.tsx pattern
- Modified badge styling uses `.graph-drawer-modified-badge` (amber/warning color)
- Toggle switch uses existing `.drawer-toggle*` classes from CSS
- Color picker shows hex value next to input via inline style (uses CSS vars for typography)

## 2026-05-19T02:50 - Final QA Results (Task 8)

### Test Environment
- Backend: Running on https://localhost:8009 (uvicorn)
- Frontend: Running on https://localhost:5173 (Vite dev server)
- Graph page route: `/graph` (state-based routing, click "Graph Visualization" in sidebar)
- DB connected: 140 docs, 2947 parent chunks, 12531 child chunks, 7780 entities

### Step A: TypeScript Compilation
- `npx tsc --noEmit` — ✅ PASSES with zero errors

### Step B: Presets QA (6 presets)
All 6 presets produce drawer content with distinct parameter values:
- ✅ **forceDirected** — baseline screenshot captured
- ✅ **hierarchical** — preset selected, drawer reflects changed values
- ✅ **circular** — preset selected, drawer reflects changed values
- ✅ **clustered** — preset selected, drawer reflects changed values
- ✅ **sparse** — preset selected, drawer reflects changed values
- ✅ **compact** — preset selected, drawer reflects changed values
- Evidence: `.sisyphus/evidence/task-8-preset-{name}.png` for all 6
- Note: Graph canvas renders behind the drawer overlay; presets are verified via drawer parameter values changing

### Step C: localStorage Persistence
- ✅ Changed linkWidth from 1.5 → 3.0 via Links section slider
- ✅ Verified localStorage contains updated config via `localStorage.getItem('thr-graph-config')`
- ✅ After page reload + re-navigation to graph page: linkWidth persists as 3.0
- Evidence: `.sisyphus/evidence/task-8-persistence-before.png`, `task-8-persistence-after.png`

### Step D: Corruption Fallback
- ✅ Set localStorage to `'not-valid-json{{{'` (malformed JSON)
- ✅ After page reload, values match DEFAULT_PRESET (forceDirected):
  - linkWidth = 1.5 ✅
  - alphaDecay = 0.020 ✅
- ✅ Console shows 2 warnings: "Invalid stored config, falling back to default" and JSON.parse error
- Evidence: `.sisyphus/evidence/task-8-corruption.png`

### Step E: Edge Cases
- ✅ Close drawer → reopen drawer — all values persisted
- ✅ "Reset to Defaults" button — all params reverted to forceDirected defaults:
  - linkWidth = 1.5 ✅
  - alphaDecay = 0.020 ✅
- Evidence: `.sisyphus/evidence/task-8-reset.png`

### Step F: Key Files Verified
- ✅ `dashboard/frontend/src/types/graph.ts` — 274 lines, GraphConfig + 6 presets
- ✅ `dashboard/frontend/src/hooks/useGraphConfig.ts` — 167 lines, hook with localStorage persistence
- ✅ `dashboard/frontend/src/components/GraphConfigDrawer.tsx` — 335 lines, drawer component
- ✅ `dashboard/frontend/src/components/GraphViewer.tsx` — 722 lines, wired with useGraphConfig
- ✅ `dashboard/frontend/src/index.css` — drawer CSS classes present

### Architecture Notes (from testing)
- Drawer is always mounted but returns null via `if (!isOpen) return null` at line 243
- Gear button is inside `{graphData && (...)}` conditional — requires backend API data to render
- Routing is state-based (no URL-based routing for internal pages)
- Sidebar navigation triggers `setCurrentPage` which renders the appropriate component
- Drawer overlay has `role="button"` and `tabIndex={0}` for keyboard accessibility
- localStorage key: `thr-graph-config`
- DEFAULT_PRESET = 'forceDirected' with linkWidth: 1.5, alphaDecay: 0.02

### All Tests: ✅ PASS
