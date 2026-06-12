/* eslint-disable react-refresh/only-export-components */
import { useCallback, useEffect, useMemo, useRef } from 'react'
import { createRoot } from 'react-dom/client'
import ForceGraph2D, { type ForceGraphMethods } from 'react-force-graph-2d'
import * as d3 from 'd3'
import type {
	GraphRenderer,
	GraphRendererProps,
	GraphNode,
	GraphEdge,
	GraphConfig,
} from '../types/graph'

// =============================================================================
// Shared Utilities
// =============================================================================

const ENTITY_COLORS: Record<string, string> = {
	PERSON: '#3B82F6',
	ORGANIZATION: '#10B981',
	LOCATION: '#F59E0B',
	CONCEPT: '#8B5CF6',
	EVENT: '#EF4444',
	PRODUCT: '#EC4899',
	TECHNOLOGY: '#06B6D4',
	TECHNICAL_TERM: '#14B8A6',
	DATE: '#84CC16',
	DEFAULT: '#6B7280',
}

const ENTITY_COLORS_BRIGHT: Record<string, string> = {
	PERSON: '#60A5FA',
	ORGANIZATION: '#34D399',
	LOCATION: '#FBBF24',
	CONCEPT: '#A78BFA',
	EVENT: '#F87171',
	PRODUCT: '#F472B6',
	TECHNOLOGY: '#22D3EE',
	TECHNICAL_TERM: '#2DD4BF',
	DATE: '#A3E635',
	DEFAULT: '#9CA3AF',
}

function getNodeColor(type: string): string {
	return ENTITY_COLORS[type] ?? ENTITY_COLORS.DEFAULT
}

function getNodeColorBright(type: string): string {
	return ENTITY_COLORS_BRIGHT[type] ?? ENTITY_COLORS_BRIGHT.DEFAULT
}

function getNodeRadius(mentions: number, config: GraphConfig): number {
	const base = config.baseRadius
	const scale = Math.log2((mentions || 1) + 1) * config.radiusScale
	return Math.min(config.maxRadius, Math.max(base, base + scale))
}

function hexToRgba(hex: string, opacity: number): string {
	const r = parseInt(hex.slice(1, 3), 16)
	const g = parseInt(hex.slice(3, 5), 16)
	const b = parseInt(hex.slice(5, 7), 16)
	return `rgba(${r}, ${g}, ${b}, ${opacity})`
}

// =============================================================================
// ForceGraph2DCanvas — Internal React Component
// =============================================================================

interface ForceGraph2DCanvasProps {
	nodes: GraphNode[]
	edges: GraphEdge[]
	config: GraphConfig
	width: number
	height: number
	graphRef: React.RefObject<ForceGraphMethods | undefined>
	selectedNodeId: string | null
	hoveredNodeId: string | null
	onNodeClick: (node: GraphNode) => void
	onNodeHover: (node: GraphNode | null) => void
	onEngineStop: () => void
}

function ForceGraph2DCanvas({
	nodes,
	edges,
	config,
	width,
	height,
	graphRef,
	selectedNodeId,
	hoveredNodeId,
	onNodeClick,
	onNodeHover,
	onEngineStop,
}: ForceGraph2DCanvasProps) {
	const hasInitialized = useRef(false)
	const initialized = useRef(false)
	useEffect(() => { initialized.current = true; }, [])

	const graphData = useMemo(
		() => ({ nodes, links: edges }),
		[nodes, edges],
	)

	const drawNode = useCallback(
		(node: GraphNode, ctx: CanvasRenderingContext2D, globalScale: number) => {
			const radius = getNodeRadius(node.mentions, config)
			const isSelected = selectedNodeId === node.id
			const isHovered = hoveredNodeId === node.id
			const x = node.x ?? 0
			const y = node.y ?? 0

			// Outer Glow
			if (isSelected || isHovered) {
				const glowRadius = radius + (isSelected ? 8 : 5)
				const gradient = ctx.createRadialGradient(x, y, radius, x, y, glowRadius)
				gradient.addColorStop(0, isSelected ? 'rgba(255, 255, 255, 0.4)' : 'rgba(255, 255, 255, 0.2)')
				gradient.addColorStop(1, 'rgba(255, 255, 255, 0)')
				ctx.beginPath()
				ctx.arc(x, y, glowRadius, 0, 2 * Math.PI)
				ctx.fillStyle = gradient
				ctx.fill()
			}

			// Main Node
			const nodeGradient = ctx.createRadialGradient(
				x - radius * 0.3, y - radius * 0.3, 0, x, y, radius,
			)
			nodeGradient.addColorStop(0, getNodeColorBright(node.type))
			nodeGradient.addColorStop(1, getNodeColor(node.type))
			ctx.beginPath()
			ctx.arc(x, y, radius, 0, 2 * Math.PI)
			ctx.fillStyle = nodeGradient
			ctx.fill()

			// Border
			ctx.beginPath()
			ctx.arc(x, y, radius, 0, 2 * Math.PI)
			ctx.strokeStyle = isSelected ? '#FFFFFF' : 'rgba(0, 0, 0, 0.3)'
			ctx.lineWidth = isSelected ? 2.5 : 1.5
			ctx.stroke()

			// Inner Highlight
			const highlightGradient = ctx.createRadialGradient(
				x - radius * 0.4, y - radius * 0.4, 0,
				x - radius * 0.2, y - radius * 0.2, radius * 0.5,
			)
			highlightGradient.addColorStop(0, 'rgba(255, 255, 255, 0.3)')
			highlightGradient.addColorStop(1, 'rgba(255, 255, 255, 0)')
			ctx.beginPath()
			ctx.arc(x, y, radius * 0.8, 0, 2 * Math.PI)
			ctx.fillStyle = highlightGradient
			ctx.fill()

			// Label
			const showLabel =
				config.showLabels &&
				(isSelected || isHovered || globalScale > config.labelThreshold)
			if (showLabel) {
				const label =
					node.name.length > 20
						? node.name.substring(0, 18) + '...'
						: node.name
				const fontSize = Math.max(
					10,
					Math.min(16, config.fontSize / globalScale),
				)
				ctx.font = `${isSelected || isHovered ? '600' : '500'} ${fontSize}px Inter, sans-serif`
				ctx.textAlign = 'center'
				ctx.textBaseline = 'top'
				const textWidth = ctx.measureText(label).width
				const padding = 4
				const labelY = y + radius + 4

				// Background
				ctx.fillStyle = 'rgba(17, 24, 39, 0.9)'
				ctx.fillRect(
					x - textWidth / 2 - padding,
					labelY - padding,
					textWidth + padding * 2,
					fontSize + padding * 2,
				)
				// Text
				ctx.fillStyle = '#F9FAFB'
				ctx.fillText(label, x, labelY)
			}
		},
		[selectedNodeId, hoveredNodeId, config],
	)

	const nodePointerAreaPaint = useCallback(
		(
			node: GraphNode,
			color: string,
			ctx: CanvasRenderingContext2D,
			globalScale: number,
		) => {
			const radius = getNodeRadius(node.mentions, config)
			const x = node.x ?? 0
			const y = node.y ?? 0

			const hitPadding = Math.max(8, 12 / globalScale)
			ctx.beginPath()
			ctx.arc(x, y, radius + hitPadding, 0, 2 * Math.PI)
			ctx.fillStyle = color
			ctx.fill()

			const showLabel =
				config.showLabels &&
				(selectedNodeId === node.id ||
					hoveredNodeId === node.id ||
					globalScale > config.labelThreshold)
			if (showLabel) {
				const label =
					node.name.length > 20
						? node.name.substring(0, 18) + '...'
						: node.name
				const fontSize = Math.max(
					10,
					Math.min(16, config.fontSize / globalScale),
				)
				ctx.font = `500 ${fontSize}px Inter, sans-serif`
				const textWidth = ctx.measureText(label).width
				const padding = 4
				const labelY = y + radius + 4

				ctx.fillRect(
					x - textWidth / 2 - padding - 2,
					labelY - padding - 2,
					textWidth + padding * 2 + 4,
					fontSize + padding * 2 + 4,
				)
			}
		},
		[selectedNodeId, hoveredNodeId, config],
	)

	const handleEngineStop = useCallback(() => {
		if (!hasInitialized.current && graphRef.current && nodes.length > 0) {
			setTimeout(() => {
				graphRef.current?.zoomToFit(400, 60)
				hasInitialized.current = true
			}, 100)
		}
		onEngineStop()
	}, [nodes.length, onEngineStop, graphRef])

	return (
		<ForceGraph2D
			// eslint-disable-next-line @typescript-eslint/no-explicit-any
			ref={graphRef as any}
			graphData={graphData}
			width={width}
			height={height}
			nodeId="id"
			nodeLabel={() => ''}
			nodeCanvasObject={drawNode}
			nodePointerAreaPaint={nodePointerAreaPaint}
			linkSource="source"
			linkTarget="target"
			linkColor={() => hexToRgba(config.linkColor, config.linkOpacity)}
			linkWidth={config.linkWidth}
			linkDirectionalArrowLength={config.arrowLength}
			linkDirectionalArrowRelPos={config.arrowRelPos}
			linkDirectionalArrowColor={() =>
				hexToRgba(config.arrowColor, config.arrowOpacity)
			}
			linkCurvature={config.linkCurvature}
			d3AlphaDecay={config.alphaDecay}
			d3VelocityDecay={config.velocityDecay}
			cooldownTicks={config.cooldownTicks}
			warmupTicks={config.warmupTicks}
			onEngineStop={handleEngineStop}
			enableNodeDrag={config.enableNodeDrag}
			enableZoomInteraction={config.enableZoom}
			enablePanInteraction={config.enablePan}
			minZoom={config.minZoom}
			maxZoom={config.maxZoom}
			onNodeClick={onNodeClick}
			onNodeHover={onNodeHover}
		/>
	)
}

// =============================================================================
// ForceGraph2DRenderer
// =============================================================================

export class ForceGraph2DRenderer implements GraphRenderer {
	readonly name = 'force-graph-2d'

	private root: ReturnType<typeof createRoot> | null = null

	/** Externally-supplied ref so the shell can call imperative methods. */
	graphRef: React.RefObject<ForceGraphMethods | undefined>

	constructor(
		graphRef?: React.RefObject<ForceGraphMethods | undefined>,
	) {
		this.graphRef = graphRef ?? { current: undefined }
	}

	render(container: HTMLElement, props: GraphRendererProps): () => void {
		if (this.root) {
			this.root.unmount()
			this.root = null
		}
		// Reset the graph ref on every remount
		;(this.graphRef as React.MutableRefObject<ForceGraphMethods | undefined>).current = undefined

		this.root = createRoot(container)
		this.root.render(
			<ForceGraph2DCanvas
				nodes={props.nodes}
				edges={props.edges}
				config={props.config}
				width={props.width ?? 800}
				height={props.height ?? 600}
				graphRef={this.graphRef}
				selectedNodeId={null}
				hoveredNodeId={null}
				onNodeClick={(node) => props.onNodeClick?.(node)}
				onNodeHover={() => {}}
				onEngineStop={() => {}}
			/>,
		)

		return () => {
			this.root?.unmount()
			this.root = null
			;(this.graphRef as React.MutableRefObject<ForceGraphMethods | undefined>).current = undefined
		}
	}
}

// =============================================================================
// D3GraphRenderer
// =============================================================================

export class D3GraphRenderer implements GraphRenderer {
	readonly name = 'd3'

	render(container: HTMLElement, props: GraphRendererProps): () => void {
		const { nodes, edges, config, onNodeClick } = props
		const w = props.width ?? container.clientWidth
		const h = props.height ?? container.clientHeight

		// Clear any existing content
		container.replaceChildren()

		// Create SVG
		const svg = d3
			.select(container)
			.append('svg')
			.attr('width', w)
			.attr('height', h)
			.style('background', config.backgroundColor)
			.style('display', 'block')

		// Arrowhead marker definition
		svg
			.append('defs')
			.append('marker')
			.attr('id', 'd3-arrowhead')
			.attr('viewBox', '0 -5 10 10')
			.attr('refX', 22)
			.attr('refY', 0)
			.attr('markerWidth', config.arrowLength)
			.attr('markerHeight', config.arrowLength)
			.attr('orient', 'auto-start-reverse')
			.append('path')
			.attr('d', 'M0,-5L10,0L0,5')
			.attr('fill', config.arrowColor)
			.attr('opacity', config.arrowOpacity)

		// Zoom group
		const zoomGroup = svg.append('g')

		// Zoom behavior
		const zoomBehavior = d3
			.zoom<SVGSVGElement, unknown>()
			.scaleExtent([config.minZoom, config.maxZoom])
			.on('zoom', (event: d3.D3ZoomEvent<SVGSVGElement, unknown>) => {
				zoomGroup.attr('transform', event.transform.toString())
			})

		if (config.enableZoom) {
			// eslint-disable-next-line @typescript-eslint/no-explicit-any
			svg.call(zoomBehavior as any)
		}

		// Prepare data copies so D3 force can mutate x/y/vx/vy
		const simNodes: d3.SimulationNodeDatum[] = nodes.map((n: GraphNode) => ({
			...n,
			x: n.x ?? w / 2 + (Math.random() - 0.5) * 200,
			y: n.y ?? h / 2 + (Math.random() - 0.5) * 200,
		}))

		const simLinks: d3.SimulationLinkDatum<d3.SimulationNodeDatum>[] = edges.map(
			(e: GraphEdge) => {
				const sourceIdx = nodes.findIndex((n: GraphNode) => n.id === e.source)
				const targetIdx = nodes.findIndex((n: GraphNode) => n.id === e.target)
				return {
					...e,
					source: sourceIdx >= 0 ? simNodes[sourceIdx] : e.source,
					target: targetIdx >= 0 ? simNodes[targetIdx] : e.target,
					// keep original ID refs for lookup
					_sourceId: e.source,
					_targetId: e.target,
				} as d3.SimulationLinkDatum<d3.SimulationNodeDatum> & {
					_sourceId: string
					_targetId: string
				}
			},
		)

		// Links
		const linkSelection = zoomGroup
			.append('g')
			.selectAll('line')
			.data(simLinks)
			.join('line')
			.attr('stroke', config.linkColor)
			.attr('stroke-opacity', config.linkOpacity)
			.attr('stroke-width', config.linkWidth)
			.attr('marker-end', 'url(#d3-arrowhead)')

		// Nodes
		const nodeSelection = zoomGroup
			.append('g')
			.selectAll('g')
			.data(simNodes)
			.join('g')
			.attr('cursor', config.enableNodeDrag ? 'grab' : 'pointer')

		nodeSelection
			.append('circle')
			.attr('r', (d: d3.SimulationNodeDatum) => {
				const nd = d as unknown as GraphNode
				return getNodeRadius(nd.mentions ?? 0, config)
			})
			.attr('fill', (d: d3.SimulationNodeDatum) => {
				const nd = d as unknown as GraphNode
				return getNodeColor(nd.type)
			})
			.attr('stroke', 'rgba(0, 0, 0, 0.3)')
			.attr('stroke-width', 1.5)

		if (config.showLabels) {
			nodeSelection
				.append('text')
				.text((d: d3.SimulationNodeDatum) => {
					const nd = d as unknown as GraphNode
					return nd.name.length > 20
						? nd.name.substring(0, 18) + '...'
						: nd.name
				})
				.attr('dy', (d: d3.SimulationNodeDatum) => {
					const nd = d as unknown as GraphNode
					return getNodeRadius(nd.mentions ?? 0, config) + 14
				})
				.attr('text-anchor', 'middle')
				.attr('fill', '#F9FAFB')
				.attr('font-size', config.fontSize)
				.attr('font-family', 'Inter, sans-serif')
				.attr('font-weight', '500')
		}

		// Click handler
		nodeSelection.on('click', (_event: MouseEvent, d: d3.SimulationNodeDatum) => {
			onNodeClick?.(d as unknown as GraphNode)
		})

		// Drag behavior
		if (config.enableNodeDrag) {
			const dragBehavior = d3
				.drag<SVGGElement, d3.SimulationNodeDatum>()
				.on('start', (event: d3.D3DragEvent<SVGGElement, d3.SimulationNodeDatum, unknown>, d) => {
					if (!event.active) simulation.alphaTarget(0.3).restart()
					d.fx = d.x
					d.fy = d.y
				})
				.on('drag', (event: d3.D3DragEvent<SVGGElement, d3.SimulationNodeDatum, unknown>, d) => {
					d.fx = event.x
					d.fy = event.y
				})
				.on('end', (event: d3.D3DragEvent<SVGGElement, d3.SimulationNodeDatum, unknown>, d) => {
					if (!event.active) simulation.alphaTarget(0)
					d.fx = null
					d.fy = null
				})
			// eslint-disable-next-line @typescript-eslint/no-explicit-any
			nodeSelection.call(dragBehavior as any)
		}

		// Force simulation
		const simulation = d3
			.forceSimulation(simNodes)
			.force(
				'link',
				d3
					.forceLink<d3.SimulationNodeDatum, d3.SimulationLinkDatum<d3.SimulationNodeDatum>>(
						simLinks,
					)
					.id((d) => (d as unknown as GraphNode).id)
					.distance(100),
			)
			.force(
				'charge',
				d3.forceManyBody<d3.SimulationNodeDatum>().strength(-300),
			)
			.force(
				'center',
				d3.forceCenter<d3.SimulationNodeDatum>(w / 2, h / 2),
			)
			.force(
				'collision',
				d3.forceCollide<d3.SimulationNodeDatum>().radius((d) => {
					const nd = d as unknown as GraphNode
					return getNodeRadius(nd.mentions ?? 0, config) + 3
				}),
			)
			.alphaDecay(config.alphaDecay)
			.velocityDecay(config.velocityDecay)
			.on('tick', () => {
				linkSelection
					.attr('x1', (d) => (d.source as d3.SimulationNodeDatum).x ?? 0)
					.attr('y1', (d) => (d.source as d3.SimulationNodeDatum).y ?? 0)
					.attr('x2', (d) => (d.target as d3.SimulationNodeDatum).x ?? 0)
					.attr('y2', (d) => (d.target as d3.SimulationNodeDatum).y ?? 0)

				nodeSelection.attr(
					'transform',
					(d) => `translate(${d.x ?? 0},${d.y ?? 0})`,
				)
			})

		// Disable pan if config says so (but keep zoom)
		if (!config.enablePan) {
			svg.on('.zoom', null)
		}

		// Return cleanup
		return () => {
			simulation.stop()
			svg.remove()
		}
	}
}

// =============================================================================
// Renderer Factory
// =============================================================================

export function createGraphRenderer(
	renderer: 'force-graph-2d' | 'd3' | undefined,
): GraphRenderer {
	const choice = renderer ?? 'force-graph-2d'
	if (choice === 'd3') {
		return new D3GraphRenderer()
	}
	return new ForceGraph2DRenderer()
}
