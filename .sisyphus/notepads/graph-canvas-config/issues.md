# Graph Canvas Config - Issues (Code Quality Review F2)

## 2026-05-19: Code Quality Review Results

### Build & Lint

| Check | Result |
|-------|--------|
| `npx tsc --noEmit` | PASS — zero errors |
| `npm run lint` | 30 problems total (2 warnings + 1 error in our files) |

### Issues in Our Files

#### ERROR — useGraphConfig.ts:92 (react-hooks/set-state-in-effect)
`setIsLoaded(true)` called synchronously inside `useEffect(() => {...}, [])`.
This triggers a cascading re-render on mount. React docs advise against this pattern.
- The `isLoaded` flag could be derived from `config !== null` or eliminated entirely
- Alternative: use `useRef` for tracking initial load completion instead of state

#### WARNING — GraphViewer.tsx:346 (react-hooks/exhaustive-deps)
`getNodeRadius` is used inside `drawNode` useCallback but not listed in deps.
`getNodeRadius` is defined at line 106 as a regular function in the component body,
so it's recreated on every render — making the useCallback stale across renders.
If `config` changes between renders, `drawNode` will use a stale `getNodeRadius` closure.

#### WARNING — GraphViewer.tsx:379 (react-hooks/exhaustive-deps)
Same issue: `getNodeRadius` missing from `nodePointerAreaPaint` useCallback deps.

### Code Smells (Non-Fatal)

#### Double cast: `as unknown as Partial<GraphConfig>` — GraphConfigDrawer.tsx:104, 120, 128, 135
The `pendingValues.current` is typed as `Record<string, number>` but then cast through
`unknown` to `Partial<GraphConfig>`. This bypasses TypeScript's type safety.
- `onConfigChange` expects `Partial<GraphConfig>` but receives a `Record<string, number>` cast twice
- Better: use a properly typed accumulator or `as` cast directly to `Partial<GraphConfig>`

#### Mixed semicolons — GraphViewer.tsx:1-7
Lines 1-4 (pre-existing) use semicolons. Lines 5-7 (new imports from Task 6) use no semicolons.
Project convention is no semicolons. New code matches convention but file is now inconsistent.

#### `getNodeRadius` not memoized — GraphViewer.tsx:106-110
Defined in component body as a regular function. Recreated every render.
Used by `drawNode` and `nodePointerAreaPaint`. Should be wrapped in `useCallback`.

#### Duplicate handler logic — GraphConfigDrawer.tsx:94-124
`handleSliderChange` and `handleNumberChange` share nearly identical logic
(pendingValues accumulation, debounce, commit). ~80% overlap.

#### `parseInt` on empty string — GraphConfigDrawer.tsx:112
`parseInt(value, 10)` on empty/malformed input returns `NaN`, which then gets
written to `pendingValues.current[key]` and propagated to the config.
No input validation before parseInt.

### Pre-existing Issues (NOT counted against our review)
- `any` at GraphViewer.tsx:98-99 (eslint-disabled, react-force-graph-2d library typing)
- ConfigPanel, FileUpload, GPUTelemetry, DatabaseBrowser, TenantContext, etc. — all pre-existing
