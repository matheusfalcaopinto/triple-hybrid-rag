# Pre-Phase Task 6: Graph Overlay + Pagination

## What changed
- `dashboard/backend/main.py`: Replaced `_empty_overlay()` (line 4565) with two new functions:
  - `_compute_node_overlay(entity_row)` — extracts governance/claim/obsidian/conflict data from an entity row's JSONB `metadata` column
  - `_compute_edge_overlay(relation_row)` — same for relations, adds `relationType` from the `relation_type` column
- `/v1/graphs` route (line 4722): Added cursor-based pagination (`cursor` + `limit` query params), uses `_compute_node_overlay`/`_compute_edge_overlay`, returns `degraded: true` on DB failure

## Key design decisions
1. **Overlay data comes from `metadata` JSONB column** — `rag_entities` and `rag_relations` tables don't have dedicated overlay columns (review_status, claim_ids, etc.). These live in the JSONB metadata blob. The `_compute_*_overlay` functions safely walk nested JSONB paths with a `_jsonb_field` helper that returns `None` on any miss.
2. **`sourceType` does NOT fall back to `entity_type`** — `entity_type` is already the node's `"type"` field. The overlay's `sourceType` is a governance/lifecycle field from metadata; duplicating it would be redundant and breaks the test contract.
3. **Cursor = UUID `id` on `rag_entities`** — simple, reliable, monotonic. Pagination only keys off entities (relations are fetched without cursor for simplicity since edges depend on nodes).
4. **`limit` clamped to 1–1000, default 500** — prevents abuse while allowing generous page sizes.
5. **Degraded response on DB unavailability** — returns `{"nodes": [], "edges": [], "pagination": {"has_more": false, "next_cursor": null}, "degraded": true}` instead of 500.

## Indicators built
- `needs_review` — review_status exists and is not approved/verified/passed
- `reviewed` — review_status is approved/verified/passed
- `has_claims` — claim_ids is non-empty
- `has_conflicts` — conflict_ids is non-empty
- `authoritative` — authoritative is True
- `obsidian_linked` — obsidian state exists
- `rel_{type}` — for edges, the lowercased/underscored relation type
- `source_{type}` — for nodes, the lowercased source type (if present in metadata)

## Test results
- `test_v1_contract_surfaces_are_stable` — PASSED
- `test_v1_graphs_uses_sql_corpus_graph_when_graphiti_memory_is_invalid` — PASSED
- All other 19 contract/regression tests — PASSED
- 3 pre-existing failures unrelated to this change (wizard `sourceType` attribute, query contract)

---

# Pre-Phase Task 4: D3 Graph Renderer Strategy Pattern

## Files Created/Modified
- **Created**: `dashboard/frontend/src/components/D3GraphViewer.tsx` (561 lines)
  - `ForceGraph2DCanvas` — internal React component extracting canvas rendering
  - `ForceGraph2DRenderer` — GraphRenderer impl wrapping react-force-graph-2d via createRoot
  - `D3GraphRenderer` — GraphRenderer impl using D3.js SVG force simulation
  - `createGraphRenderer()` — factory function
- **Modified**: `dashboard/frontend/src/types/graph.ts` (333 lines, was 274)
  - Added `GraphNode`, `GraphEdge` interfaces
  - Added `GraphRendererProps`, `GraphRenderer` interfaces
  - Added `renderer?: 'force-graph-2d' | 'd3'` to `GraphConfig` (defaults to force-graph-2d)
- **Modified**: `dashboard/frontend/src/components/GraphViewer.tsx` (refactored to thin shell)
  - All canvas rendering moved to ForceGraph2DCanvas in D3GraphViewer.tsx
  - Shell manages state, data fetching, filtering, controls bar, legend, detail panel
  - Delegates graph rendering via `renderer.render(container, props)` in useEffect
  - Imperative controls (zoom/fit/pause) route through ForceGraph2DRenderer.graphRef
- **Modified**: `dashboard/frontend/package.json` — d3 and @types/d3 added

## Build Status
- `cd dashboard/frontend && npm run build` exits 0
- `tsc -b` passes clean
- Vite build produces working bundle (711 KB JS chunk, d3 included)

## Key Decisions
1. **verbatimModuleSyntax**: Required `import type` for all type-only imports. `tsc --noEmit` was a false positive (tsconfig.json has empty `"files": []`); only `tsc -b` with project references does real checking.
2. **GraphViewer shell pattern**: Renderer instantiated via `createGraphRenderer(config.renderer)` in useEffect. Cleanup from previous render() runs before each new render.
3. **ForceGraph2DRenderer.graphRef**: Externally supplied ref enables shell to call imperative methods (zoomToFit, centerAt, pauseAnimation). D3 renderer has no such ref — shell controls gracefully skip when renderer is 'd3'.
4. **D3 renderer**: Uses d3-force (many-body, link, center, collision), d3-zoom for pan/zoom, SVG markers for arrowheads, d3-drag for node dragging. Respects config: colors, radius, label threshold, physics params.
5. **GraphConfigDrawer / useGraphConfig unchanged**: `renderer` field is in GraphConfig but not exposed in drawer UI. Presets don't include renderer (layout presets are separate from renderer choice).

---

# Task 13: Capability Registry Entries + Config Flags for Non-DONE Features

## What changed
- `src/triple_hybrid_rag/config.py`: Added 86 new `rag_*_enabled` config flag fields to `RAGConfig`, all defaulting to `False`
- Analysis: Parsed FEATURE_LEDGER.md (168 features), cross-referenced with existing RAGConfig fields and CAPABILITY_REGISTRY entries

## Key decisions
1. **Only add for features with `config_flag: null` in the ledger** — 84 non-DONE features had null config_flag. Also added 2 extra flags (`rag_bm25_lexical_backend_enabled`, `rag_code_aware_ingestion_enabled`) that were referenced by existing CapabilityDefinition entries but missing from RAGConfig. Skipped `rag_agentic_rag_enabled` and `rag_corrective_rag_enabled` (already existed).
2. **Pattern**: `rag_{capability_id}_enabled: bool = Field(default=False, description="Enable {name}")` — follows existing `rag_web_search_enabled` pattern.
3. **Section organization**: Grouped by lifecycle state (Absent, Gated, Partial, Scaffold) with clear section headers matching FEATURE_LEDGER categories.
4. **No capability entries needed**: The `_ledger_capability_registry()` auto-generation in capabilities.py already creates entries for ALL 168 features via `CAPABILITY_REGISTRY.update()`. All non-DONE features already have CapabilityDefinition entries with correct lifecycle states via the `_ledger_lifecycle()` mapping.
5. **No existing code modified**: Only additive append to config.py. Existing field defaults unchanged.

## Verification results
- `uv run ruff check src/triple_hybrid_rag/capabilities.py` → clean (0 errors)
- `uv run ruff check src/triple_hybrid_rag/config.py` → 5 pre-existing errors only (deprecated typing.Dict/List — none from new code)
- `RAGConfig()` instantiation → OK
- `CAPABILITY_REGISTRY` → 168 entries (1:1 with ledger): 103 production_ready, 44 absent, 14 implemented_disabled, 4 scaffold_only, 3 implemented_gated
- Total rag_* fields: 210 → 296 (+86)
- Existing field defaults verified untouched (rag_enabled=True, rag_self_rag_enabled=False, etc.)
- All new flags default to False
