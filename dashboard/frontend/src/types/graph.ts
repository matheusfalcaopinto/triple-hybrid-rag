/**
 * Graph canvas configuration types for the knowledge graph visualization.
 *
 * Used by GraphViewer, ConfigPanel, and preset management.
 *
 * @module types/graph
 */

/**
 * Configuration options for the graph canvas.
 *
 * Controls physics, link rendering, node sizing, colors, and camera behavior
 * for react-force-graph-2d.
 */
export interface GraphConfig {
	// ── Physics ────────────────────────────────────────────────────────────────
	/** Velocity decay rate per tick (0–1).   Default: 0.02 */
	alphaDecay: number
	/** Momentum damping factor (0–1).        Default: 0.35 */
	velocityDecay: number
	/** Ticks before simulation freezes (0–500).  Default: 120 */
	cooldownTicks: number
	/** Ticks to pre-warm (0–100).            Default: 30 */
	warmupTicks: number
	/** Allow node dragging.                  Default: true */
	enableNodeDrag: boolean

	// ── Links ──────────────────────────────────────────────────────────────────
	/** Stroke width for edges (0.5–5).       Default: 1.5 */
	linkWidth: number
	/** Link stroke opacity (0–1).            Default: 0.35 */
	linkOpacity: number
	/** Link curvature radius (0–0.5).        Default: 0.15 */
	linkCurvature: number
	/** Arrowhead length in px (0–20).        Default: 8 */
	arrowLength: number
	/** Arrowhead position along link (0–1).  Default: 0.85 */
	arrowRelPos: number
	/** Arrowhead opacity (0–1).              Default: 0.8 */
	arrowOpacity: number

	// ── Nodes ──────────────────────────────────────────────────────────────────
	/** Minimum node radius in px (2–15).     Default: 6 */
	baseRadius: number
	/** Maximum node radius in px (10–50).    Default: 28 */
	maxRadius: number
	/** Radius scaling factor (1–10).         Default: 4 */
	radiusScale: number
	/** Zoom level to show labels (0.1–2).    Default: 0.8 */
	labelThreshold: number
	/** Label font size in px (8–20).         Default: 12 */
	fontSize: number
	/** Show node labels.                     Default: true */
	showLabels: boolean

	// ── Colors ─────────────────────────────────────────────────────────────────
	/** Link stroke color (hex).              Default: "#94a3b8" */
	linkColor: string
	/** Arrowhead fill color (hex).           Default: "#e2e8f0" */
	arrowColor: string
	/** Canvas background fill (hex).         Default: "#0f172a" */
	backgroundColor: string

	// ── Camera ─────────────────────────────────────────────────────────────────
	/** Minimum zoom level (0.1–1).           Default: 0.2 */
	minZoom: number
	/** Maximum zoom level (5–20).            Default: 12 */
	maxZoom: number
	/** Enable scroll-wheel zoom.             Default: true */
	enableZoom: boolean
	/** Enable pan/drag to move viewport.     Default: true */
	enablePan: boolean
}

/** A named, reusable graph configuration preset. */
export type GraphPreset = GraphConfig & {
	name: string
	description: string
}

// ── Presets ──────────────────────────────────────────────────────────────────

/** Default force-directed layout with balanced physics. */
export const forceDirected: GraphPreset = {
	alphaDecay: 0.02,
	velocityDecay: 0.35,
	cooldownTicks: 120,
	warmupTicks: 30,
	enableNodeDrag: true,
	linkWidth: 1.5,
	linkOpacity: 0.35,
	linkCurvature: 0.15,
	arrowLength: 8,
	arrowRelPos: 0.85,
	arrowOpacity: 0.8,
	baseRadius: 6,
	maxRadius: 28,
	radiusScale: 4,
	labelThreshold: 0.8,
	fontSize: 12,
	showLabels: true,
	linkColor: '#94a3b8',
	arrowColor: '#e2e8f0',
	backgroundColor: '#0f172a',
	minZoom: 0.2,
	maxZoom: 12,
	enableZoom: true,
	enablePan: true,
	name: 'Force-Directed',
	description: 'Default force-directed layout with balanced physics',
}

/** Tree-like layout with strong directional forces. */
export const hierarchical: GraphPreset = {
	alphaDecay: 0.01,
	velocityDecay: 0.6,
	cooldownTicks: 200,
	warmupTicks: 50,
	enableNodeDrag: true,
	linkWidth: 1.5,
	linkOpacity: 0.35,
	linkCurvature: 0.1,
	arrowLength: 12,
	arrowRelPos: 0.9,
	arrowOpacity: 0.9,
	baseRadius: 6,
	maxRadius: 24,
	radiusScale: 3,
	labelThreshold: 0.6,
	fontSize: 11,
	showLabels: true,
	linkColor: '#64748b',
	arrowColor: '#cbd5e1',
	backgroundColor: '#0f172a',
	minZoom: 0.2,
	maxZoom: 12,
	enableZoom: true,
	enablePan: true,
	name: 'Hierarchical',
	description: 'Tree-like layout with strong directional forces',
}

/** Radial arrangement with curved links. */
export const circular: GraphPreset = {
	alphaDecay: 0.015,
	velocityDecay: 0.25,
	cooldownTicks: 150,
	warmupTicks: 40,
	enableNodeDrag: false,
	linkWidth: 1.2,
	linkOpacity: 0.25,
	linkCurvature: 0.25,
	arrowLength: 6,
	arrowRelPos: 0.8,
	arrowOpacity: 0.7,
	baseRadius: 5,
	maxRadius: 30,
	radiusScale: 5,
	labelThreshold: 0.5,
	fontSize: 10,
	showLabels: true,
	linkColor: '#475569',
	arrowColor: '#94a3b8',
	backgroundColor: '#0f172a',
	minZoom: 0.15,
	maxZoom: 15,
	enableZoom: true,
	enablePan: true,
	name: 'Circular',
	description: 'Radial arrangement with curved links',
}

/** Tightly grouped nodes with prominent links. */
export const clustered: GraphPreset = {
	alphaDecay: 0.03,
	velocityDecay: 0.4,
	cooldownTicks: 100,
	warmupTicks: 20,
	enableNodeDrag: true,
	linkWidth: 3.0,
	linkOpacity: 0.5,
	linkCurvature: 0.1,
	arrowLength: 10,
	arrowRelPos: 0.85,
	arrowOpacity: 0.85,
	baseRadius: 8,
	maxRadius: 35,
	radiusScale: 4,
	labelThreshold: 0.7,
	fontSize: 13,
	showLabels: true,
	linkColor: '#6366f1',
	arrowColor: '#818cf8',
	backgroundColor: '#0f172a',
	minZoom: 0.2,
	maxZoom: 12,
	enableZoom: true,
	enablePan: true,
	name: 'Clustered',
	description: 'Tightly grouped nodes with prominent links',
}

/** Widely spread nodes with subtle connections. */
export const sparse: GraphPreset = {
	alphaDecay: 0.01,
	velocityDecay: 0.2,
	cooldownTicks: 300,
	warmupTicks: 60,
	enableNodeDrag: false,
	linkWidth: 1.0,
	linkOpacity: 0.2,
	linkCurvature: 0.3,
	arrowLength: 4,
	arrowRelPos: 0.75,
	arrowOpacity: 0.5,
	baseRadius: 4,
	maxRadius: 22,
	radiusScale: 6,
	labelThreshold: 1.0,
	fontSize: 10,
	showLabels: true,
	linkColor: '#475569',
	arrowColor: '#64748b',
	backgroundColor: '#0f172a',
	minZoom: 0.1,
	maxZoom: 18,
	enableZoom: true,
	enablePan: true,
	name: 'Sparse',
	description: 'Widely spread nodes with subtle connections',
}

/** Densely packed compact layout with small nodes. */
export const compact: GraphPreset = {
	alphaDecay: 0.05,
	velocityDecay: 0.5,
	cooldownTicks: 80,
	warmupTicks: 15,
	enableNodeDrag: true,
	linkWidth: 2.0,
	linkOpacity: 0.4,
	linkCurvature: 0.05,
	arrowLength: 5,
	arrowRelPos: 0.9,
	arrowOpacity: 0.75,
	baseRadius: 3,
	maxRadius: 20,
	radiusScale: 2,
	labelThreshold: 0.4,
	fontSize: 9,
	showLabels: false,
	linkColor: '#a78bfa',
	arrowColor: '#c4b5fd',
	backgroundColor: '#0f172a',
	minZoom: 0.3,
	maxZoom: 10,
	enableZoom: true,
	enablePan: true,
	name: 'Compact',
	description: 'Densely packed compact layout with small nodes',
}

/** Map of all available presets keyed by their identifier. */
export const PRESETS: Record<string, GraphPreset> = {
	forceDirected,
	hierarchical,
	circular,
	clustered,
	sparse,
	compact,
}

/** Default preset identifier used on initial load. */
export const DEFAULT_PRESET = 'forceDirected'

export interface GraphNode {
	id: string
	name: string
	type: string
	mentions: number
	x?: number
	y?: number
}

export interface GraphEdge {
	id: string
	source: string
	target: string
	type: string
	confidence: number | null
}

export interface GraphRendererProps {
	nodes: GraphNode[]
	edges: GraphEdge[]
	config: GraphConfig
	width: number
	height: number
	selectedNodeId: string | null
	hoveredNodeId: string | null
	onNodeClick: (node: GraphNode) => void
	onNodeHover: (node: GraphNode | null) => void
	onEngineStop: () => void
}

export interface GraphRenderer {
	name: string
	render: (container: HTMLElement, props: GraphRendererProps) => () => void
}
