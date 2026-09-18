import { useState, useEffect, useCallback, useRef, useMemo } from "react";
import ForceGraph2D, { type ForceGraphMethods } from "react-force-graph-2d";
import { useGraph, useGraphOperations } from "../hooks/useApi";
import type {
  EntityDetails,
  GraphData,
  GraphOperationResponse,
} from "../hooks/useApi";
import { useGraphConfig } from "../hooks/useGraphConfig";
import type { GraphConfig } from "../types/graph";
import GraphConfigDrawer from "./GraphConfigDrawer";
import { GraphWriteQueuePanel } from "./GraphWriteQueuePanel";

// =============================================================================
// Types & Interfaces
// =============================================================================

interface ForceNode {
  id: string;
  name: string;
  type: string;
  mentions: number;
  x?: number;
  y?: number;
  vx?: number;
  vy?: number;
  fx?: number;
  fy?: number;
  [key: string]: unknown;
}

interface ForceLink {
  id: string;
  source: string;
  target: string;
  type: string;
  confidence: number | null;
  [key: string]: unknown;
}

interface ForceGraphData {
  nodes: ForceNode[];
  links: ForceLink[];
}

// =============================================================================
// Design System & Theme Configuration
// =============================================================================

const ENTITY_COLORS: Record<string, string> = {
  PERSON: "#3B82F6",
  ORGANIZATION: "#10B981",
  LOCATION: "#F59E0B",
  CONCEPT: "#8B5CF6",
  EVENT: "#EF4444",
  PRODUCT: "#EC4899",
  TECHNOLOGY: "#06B6D4",
  TECHNICAL_TERM: "#14B8A6",
  DATE: "#84CC16",
  DEFAULT: "#6B7280",
};

const ENTITY_COLORS_BRIGHT: Record<string, string> = {
  PERSON: "#60A5FA",
  ORGANIZATION: "#34D399",
  LOCATION: "#FBBF24",
  CONCEPT: "#A78BFA",
  EVENT: "#F87171",
  PRODUCT: "#F472B6",
  TECHNOLOGY: "#22D3EE",
  TECHNICAL_TERM: "#2DD4BF",
  DATE: "#A3E635",
  DEFAULT: "#9CA3AF",
};

const getNodeColor = (type: string): string =>
  ENTITY_COLORS[type] || ENTITY_COLORS.DEFAULT;
const getNodeColorBright = (type: string): string =>
  ENTITY_COLORS_BRIGHT[type] || ENTITY_COLORS_BRIGHT.DEFAULT;

function hexToRgba(hex: string, opacity: number): string {
  const r = parseInt(hex.slice(1, 3), 16);
  const g = parseInt(hex.slice(3, 5), 16);
  const b = parseInt(hex.slice(5, 7), 16);
  return `rgba(${r}, ${g}, ${b}, ${opacity})`;
}

function formatOperationResult(result: GraphOperationResponse | null): string {
  if (!result) return "No graph operation has run yet.";
  return JSON.stringify(result, null, 2);
}

function defaultTimestamp(offsetMs = 0): string {
  return new Date(Date.now() + offsetMs).toISOString();
}

function metadataValue(record: unknown, keys: string[]): unknown {
  if (!record || typeof record !== "object") return undefined;
  const values = record as Record<string, unknown>;
  for (const key of keys) {
    if (values[key] !== undefined && values[key] !== null) return values[key];
  }
  return undefined;
}

function metadataString(record: unknown, keys: string[]): string | null {
  const value = metadataValue(record, keys);
  return typeof value === "string" && value.trim() ? value : null;
}

function graphStatus(
  data: GraphData | null,
): "disabled" | "failed" | "empty" | "ok" | null {
  if (!data) return null;
  const status = metadataString(data.metadata, [
    "graph_status",
    "status",
    "channel_status",
  ]);
  if (status === "disabled") return "disabled";
  if (status === "failed") return "failed";
  if (data.error) return "failed";
  if (data.nodes.length === 0) return "empty";
  return "ok";
}

function mentionDetail(mention: unknown): string {
  const parts: string[] = [];
  const page = metadataValue(mention, ["page", "page_number"]);
  const occurrence = metadataString(mention, ["occurrence_id"]);
  const chunk = metadataString(mention, ["chunk_id"]);
  if (page !== undefined) parts.push(`page ${String(page)}`);
  if (occurrence) parts.push(`occurrence ${occurrence}`);
  if (chunk) parts.push(`chunk ${chunk}`);
  return parts.join(" · ");
}

function relationBadges(relation: unknown): string[] {
  const sourceCount = metadataValue(relation, [
    "source_count",
    "evidence_count",
  ]);
  const status = metadataString(relation, ["status", "publication_status"]);
  const occurrence = metadataString(relation, ["occurrence_id"]);
  return [
    typeof sourceCount === "number" ? `${sourceCount} source(s)` : null,
    status,
    occurrence ? `occurrence ${occurrence}` : null,
  ].filter((value): value is string => Boolean(value));
}

// =============================================================================
// Component
// =============================================================================

export function GraphViewer() {
  const { loading, error, getGraphData, getEntityDetails } = useGraph();
  const {
    loading: operationLoading,
    error: operationError,
    getProviderStatus,
    checkProvenanceUrls,
    cascadeReevaluate,
    applyTemporalDecay,
    appendGraphEvent,
    replayGraphEvents,
  } = useGraphOperations();

  const [graphData, setGraphData] = useState<GraphData | null>(null);
  const [selectedNode, setSelectedNode] = useState<ForceNode | null>(null);
  const [hoveredNode, setHoveredNode] = useState<ForceNode | null>(null);
  const [entityDetails, setEntityDetails] = useState<EntityDetails | null>(
    null,
  );
  const [loadingDetails, setLoadingDetails] = useState(false);
  const [filterType, setFilterType] = useState<string>("all");
  const [searchTerm, setSearchTerm] = useState("");
  const [isSimulationRunning, setIsSimulationRunning] = useState(true);
  const [hasInitialized, setHasInitialized] = useState(false);

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const graphRef = useRef<ForceGraphMethods<any, any> | undefined>(undefined);
  const containerRef = useRef<HTMLDivElement>(null);
  const [dimensions, setDimensions] = useState({ width: 800, height: 600 });

  const { config, setConfig, setPreset, resetToDefaults, isLoaded } =
    useGraphConfig();
  const [isDrawerOpen, setIsDrawerOpen] = useState(false);
  const [operationResult, setOperationResult] =
    useState<GraphOperationResponse | null>(null);
  const [urlInput, setUrlInput] = useState("https://example.com/source");
  const [allowHostsInput, setAllowHostsInput] = useState("example.com");
  const [factId, setFactId] = useState("fact:demo");
  const [eventId, setEventId] = useState("event:demo");
  const [topicId, setTopicId] = useState("topic:demo");
  const [sourceId, setSourceId] = useState("dashboard:graph");
  const [informationType, setInformationType] = useState("structural");
  const [confidence, setConfidence] = useState("0.9");
  const [cascadeTrigger, setCascadeTrigger] = useState("fact_updated");
  const [graphEventType, setGraphEventType] = useState("CONTESTED");

  const getNodeRadius = useCallback(
    (mentions: number): number => {
      const base = config.baseRadius;
      const scale = Math.log2((mentions || 1) + 1) * config.radiusScale;
      return Math.min(config.maxRadius, Math.max(base, base + scale));
    },
    [config],
  );

  // -------------------------------------------------------------------------
  // Data Fetching
  // -------------------------------------------------------------------------

  const loadGraph = useCallback(async () => {
    setHasInitialized(false);
    const data = await getGraphData();
    if (data) {
      setGraphData(data);
    }
  }, [getGraphData]);

  const loadEntityDetails = useCallback(
    async (node: ForceNode) => {
      setLoadingDetails(true);
      try {
        const details = await getEntityDetails(node.id);
        setEntityDetails(details);
      } catch (err) {
        console.error("Failed to load entity details:", err);
      } finally {
        setLoadingDetails(false);
      }
    },
    [getEntityDetails],
  );

  useEffect(() => {
    loadGraph();
  }, [loadGraph]);

  // -------------------------------------------------------------------------
  // Memoized Graph Data (CRITICAL for stability)
  // -------------------------------------------------------------------------

  const filteredGraphData: ForceGraphData = useMemo(() => {
    if (!graphData) return { nodes: [], links: [] };

    // Deduplicate nodes by ID (keep first occurrence)
    const seenNodeIds = new Set<string>();
    const filteredNodes: ForceNode[] = graphData.nodes
      .filter((node) => {
        // Skip duplicates
        if (seenNodeIds.has(node.id)) return false;
        seenNodeIds.add(node.id);

        const matchesType = filterType === "all" || node.type === filterType;
        const matchesSearch =
          !searchTerm ||
          node.name.toLowerCase().includes(searchTerm.toLowerCase());
        return matchesType && matchesSearch;
      })
      .map((node) => ({
        ...node,
        x: undefined,
        y: undefined,
      }));

    const validNodeIds = new Set(filteredNodes.map((n) => n.id));

    // Deduplicate links by ID
    const seenLinkIds = new Set<string>();
    const filteredLinks: ForceLink[] = graphData.edges
      .filter((edge) => {
        if (seenLinkIds.has(edge.id)) return false;
        seenLinkIds.add(edge.id);

        const sourceId = edge.source;
        const targetId = edge.target;
        return validNodeIds.has(sourceId) && validNodeIds.has(targetId);
      })
      .map((edge) => ({ ...edge }));

    return { nodes: filteredNodes, links: filteredLinks };
  }, [graphData, filterType, searchTerm]);

  // -------------------------------------------------------------------------
  // Layout & Resizing
  // -------------------------------------------------------------------------

  useEffect(() => {
    const updateDimensions = () => {
      if (containerRef.current) {
        const rect = containerRef.current.getBoundingClientRect();
        setDimensions({
          width: Math.max(400, Math.floor(rect.width) || 800),
          height: Math.max(400, Math.floor(rect.height) || 600),
        });
      }
    };

    updateDimensions();
    window.addEventListener("resize", updateDimensions);

    const timer = setTimeout(updateDimensions, 100);

    return () => {
      window.removeEventListener("resize", updateDimensions);
      clearTimeout(timer);
    };
  }, [selectedNode]);

  // -------------------------------------------------------------------------
  // Auto-center on load
  // -------------------------------------------------------------------------

  const handleEngineStop = useCallback(() => {
    if (
      !hasInitialized &&
      graphRef.current &&
      filteredGraphData.nodes.length > 0
    ) {
      setTimeout(() => {
        graphRef.current?.zoomToFit(400, 60);
        setHasInitialized(true);
        setIsSimulationRunning(false);
      }, 100);
    }
  }, [hasInitialized, filteredGraphData.nodes.length]);

  // -------------------------------------------------------------------------
  // Interaction Handlers
  // -------------------------------------------------------------------------

  const handleNodeClick = useCallback(
    (node: ForceNode) => {
      setSelectedNode(node);
      loadEntityDetails(node);

      if (graphRef.current) {
        graphRef.current.centerAt(node.x, node.y, 800);
        setTimeout(() => {
          graphRef.current?.zoom(3, 800);
        }, 200);
      }
    },
    [loadEntityDetails],
  );

  const handleNodeHover = useCallback((node: ForceNode | null) => {
    setHoveredNode(node);
  }, []);

  const handleZoomIn = useCallback(() => {
    if (graphRef.current) {
      graphRef.current.zoom(graphRef.current.zoom() * 1.5, 400);
    }
  }, []);

  const handleZoomOut = useCallback(() => {
    if (graphRef.current) {
      graphRef.current.zoom(graphRef.current.zoom() / 1.5, 400);
    }
  }, []);

  const handleZoomToFit = useCallback(() => {
    if (graphRef.current) {
      graphRef.current.zoomToFit(400, 60);
    }
  }, []);

  const handleToggleSimulation = useCallback(() => {
    if (graphRef.current) {
      if (isSimulationRunning) {
        graphRef.current.pauseAnimation();
      } else {
        graphRef.current.resumeAnimation();
      }
      setIsSimulationRunning(!isSimulationRunning);
    }
  }, [isSimulationRunning]);

  const handleCloseDetails = useCallback(() => {
    setSelectedNode(null);
    setEntityDetails(null);
  }, []);

  const parseList = useCallback(
    (value: string): string[] =>
      value
        .split(",")
        .map((item) => item.trim())
        .filter(Boolean),
    [],
  );

  const runProviderStatus = useCallback(async () => {
    const result = await getProviderStatus(5);
    if (result) setOperationResult(result);
  }, [getProviderStatus]);

  const runUrlCheck = useCallback(async () => {
    const result = await checkProvenanceUrls({
      urls: parseList(urlInput),
      allow_hosts: parseList(allowHostsInput),
      fetch_http: false,
    });
    if (result) setOperationResult(result);
  }, [allowHostsInput, checkProvenanceUrls, parseList, urlInput]);

  const runCascade = useCallback(async () => {
    const result = await cascadeReevaluate({
      fact_id: factId.trim() || "fact:demo",
      event_id: eventId.trim() || "event:demo",
      trigger: cascadeTrigger.trim() || "fact_updated",
      confidence: Number.parseFloat(confidence) || 1,
      max_depth: 3,
      min_dependency_confidence: 0,
    });
    if (result) setOperationResult(result);
  }, [cascadeReevaluate, cascadeTrigger, confidence, eventId, factId]);

  const runTemporalDecay = useCallback(async () => {
    const result = await applyTemporalDecay({
      confidence: Number.parseFloat(confidence) || 1,
      information_type: informationType.trim() || "structural",
      fact_timestamp: defaultTimestamp(-30 * 24 * 60 * 60 * 1000),
      reference_timestamp: defaultTimestamp(),
      enabled: true,
    });
    if (result) setOperationResult(result);
  }, [applyTemporalDecay, confidence, informationType]);

  const runAppendEvent = useCallback(async () => {
    const result = await appendGraphEvent({
      topic_id: topicId.trim() || "topic:demo",
      fact_id: factId.trim() || "fact:demo",
      event_type: graphEventType.trim() || "CONTESTED",
      occurred_at: defaultTimestamp(),
      source_id: sourceId.trim() || "dashboard:graph",
      confidence: Number.parseFloat(confidence) || 1,
      payload: { surface: "graph_viewer" },
      metadata: { client_surface: "dashboard_frontend" },
      sequence: 0,
    });
    if (result) setOperationResult(result);
  }, [appendGraphEvent, confidence, factId, graphEventType, sourceId, topicId]);

  const runReplayEvents = useCallback(async () => {
    const result = await replayGraphEvents(
      topicId.trim() || "topic:demo",
      false,
    );
    if (result) setOperationResult(result);
  }, [replayGraphEvents, topicId]);

  // -------------------------------------------------------------------------
  // Custom Canvas Rendering
  // -------------------------------------------------------------------------

  const drawNode = useCallback(
    (node: ForceNode, ctx: CanvasRenderingContext2D, globalScale: number) => {
      const radius = getNodeRadius(node.mentions);
      const isSelected = selectedNode?.id === node.id;
      const isHovered = hoveredNode?.id === node.id;
      const x = node.x ?? 0;
      const y = node.y ?? 0;

      // Outer Glow
      if (isSelected || isHovered) {
        const glowRadius = radius + (isSelected ? 8 : 5);
        const gradient = ctx.createRadialGradient(
          x,
          y,
          radius,
          x,
          y,
          glowRadius,
        );
        gradient.addColorStop(
          0,
          isSelected ? "rgba(255, 255, 255, 0.4)" : "rgba(255, 255, 255, 0.2)",
        );
        gradient.addColorStop(1, "rgba(255, 255, 255, 0)");
        ctx.beginPath();
        ctx.arc(x, y, glowRadius, 0, 2 * Math.PI);
        ctx.fillStyle = gradient;
        ctx.fill();
      }

      // Main Node
      const nodeGradient = ctx.createRadialGradient(
        x - radius * 0.3,
        y - radius * 0.3,
        0,
        x,
        y,
        radius,
      );
      nodeGradient.addColorStop(0, getNodeColorBright(node.type));
      nodeGradient.addColorStop(1, getNodeColor(node.type));
      ctx.beginPath();
      ctx.arc(x, y, radius, 0, 2 * Math.PI);
      ctx.fillStyle = nodeGradient;
      ctx.fill();

      // Border
      ctx.beginPath();
      ctx.arc(x, y, radius, 0, 2 * Math.PI);
      ctx.strokeStyle = isSelected ? "#FFFFFF" : "rgba(0, 0, 0, 0.3)";
      ctx.lineWidth = isSelected ? 2.5 : 1.5;
      ctx.stroke();

      // Inner Highlight
      const highlightGradient = ctx.createRadialGradient(
        x - radius * 0.4,
        y - radius * 0.4,
        0,
        x - radius * 0.2,
        y - radius * 0.2,
        radius * 0.5,
      );
      highlightGradient.addColorStop(0, "rgba(255, 255, 255, 0.3)");
      highlightGradient.addColorStop(1, "rgba(255, 255, 255, 0)");
      ctx.beginPath();
      ctx.arc(x, y, radius * 0.8, 0, 2 * Math.PI);
      ctx.fillStyle = highlightGradient;
      ctx.fill();

      // Label
      const showLabel =
        config.showLabels &&
        (isSelected || isHovered || globalScale > config.labelThreshold);
      if (showLabel) {
        const label =
          node.name.length > 20
            ? node.name.substring(0, 18) + "..."
            : node.name;
        const fontSize = Math.max(
          10,
          Math.min(16, config.fontSize / globalScale),
        );
        ctx.font = `${isSelected || isHovered ? "600" : "500"} ${fontSize}px Inter, sans-serif`;
        ctx.textAlign = "center";
        ctx.textBaseline = "top";
        const textWidth = ctx.measureText(label).width;
        const padding = 4;
        const labelY = y + radius + 4;

        // Background
        ctx.fillStyle = "rgba(17, 24, 39, 0.9)";
        ctx.fillRect(
          x - textWidth / 2 - padding,
          labelY - padding,
          textWidth + padding * 2,
          fontSize + padding * 2,
        );

        // Text
        ctx.fillStyle = "#F9FAFB";
        ctx.fillText(label, x, labelY);
      }
    },
    [selectedNode, hoveredNode, config, getNodeRadius],
  );

  const nodePointerAreaPaint = useCallback(
    (
      node: ForceNode,
      color: string,
      ctx: CanvasRenderingContext2D,
      globalScale: number,
    ) => {
      const radius = getNodeRadius(node.mentions);
      const x = node.x ?? 0;
      const y = node.y ?? 0;

      // Draw circular hit area for the node itself (with padding for easier clicking)
      const hitPadding = Math.max(8, 12 / globalScale); // Larger hit area when zoomed out
      ctx.beginPath();
      ctx.arc(x, y, radius + hitPadding, 0, 2 * Math.PI);
      ctx.fillStyle = color;
      ctx.fill();

      // Also include the label area in the hit zone
      // Labels are shown when: selected, hovered, or globalScale > 0.8
      const showLabel =
        config.showLabels &&
        (selectedNode?.id === node.id ||
          hoveredNode?.id === node.id ||
          globalScale > config.labelThreshold);
      if (showLabel) {
        const label =
          node.name.length > 20
            ? node.name.substring(0, 18) + "..."
            : node.name;
        const fontSize = Math.max(
          10,
          Math.min(16, config.fontSize / globalScale),
        );
        ctx.font = `500 ${fontSize}px Inter, sans-serif`;
        const textWidth = ctx.measureText(label).width;
        const padding = 4;
        const labelY = y + radius + 4;

        // Draw rectangle hit area for the label
        ctx.fillRect(
          x - textWidth / 2 - padding - 2,
          labelY - padding - 2,
          textWidth + padding * 2 + 4,
          fontSize + padding * 2 + 4,
        );
      }
    },
    [selectedNode, hoveredNode, config, getNodeRadius],
  );

  // -------------------------------------------------------------------------
  // Render
  // -------------------------------------------------------------------------

  const nodeCount = filteredGraphData.nodes.length;
  const linkCount = filteredGraphData.links.length;
  const graphWidth = selectedNode
    ? Math.floor(dimensions.width * 0.65)
    : dimensions.width;
  const currentGraphStatus = graphStatus(graphData);
  const backendUnavailable =
    graphData?.error ||
    error ||
    (currentGraphStatus === "failed" ? "Graph retrieval failed" : null);

  return (
    <div className="animate-fadeIn">
      {/* Header */}
      <div
        className="page-header"
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "flex-start",
        }}
      >
        <div>
          <h2>Knowledge Graph</h2>
          <p>Interactive visualization of entities and their relationships</p>
        </div>
        <button
          onClick={loadGraph}
          className="btn btn-secondary"
          disabled={loading}
        >
          {loading ? "Loading..." : "Refresh Data"}
        </button>
      </div>

      {/* Controls Bar */}
      {graphData && (
        <div
          style={{
            display: "flex",
            gap: "var(--space-3)",
            marginBottom: "var(--space-4)",
            flexWrap: "wrap",
            alignItems: "center",
          }}
        >
          <div
            className="card"
            style={{
              padding: "var(--space-2) var(--space-3)",
              display: "flex",
              gap: "var(--space-4)",
              background: "var(--color-bg-tertiary)",
            }}
          >
            <span style={{ fontSize: "var(--text-sm)" }}>
              <strong style={{ color: "var(--color-accent-primary)" }}>
                {nodeCount}
              </strong>{" "}
              nodes
            </span>
            <span style={{ fontSize: "var(--text-sm)" }}>
              <strong style={{ color: "var(--color-accent-primary)" }}>
                {linkCount}
              </strong>{" "}
              edges
            </span>
          </div>

          <div style={{ position: "relative" }}>
            <input
              type="text"
              placeholder="Search entities..."
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
              style={{
                padding: "var(--space-2) var(--space-3)",
                paddingLeft: "var(--space-8)",
                borderRadius: "var(--radius-md)",
                border: "1px solid var(--color-border)",
                background: "var(--color-bg-secondary)",
                color: "var(--color-text-primary)",
                minWidth: 220,
                fontSize: "var(--text-sm)",
              }}
            />
            <svg
              style={{
                position: "absolute",
                left: 10,
                top: "50%",
                transform: "translateY(-50%)",
                opacity: 0.5,
              }}
              width="16"
              height="16"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
            >
              <circle cx="11" cy="11" r="8" />
              <line x1="21" y1="21" x2="16.65" y2="16.65" />
            </svg>
          </div>

          <select
            value={filterType}
            onChange={(e) => setFilterType(e.target.value)}
            style={{
              padding: "var(--space-2) var(--space-3)",
              borderRadius: "var(--radius-md)",
              border: "1px solid var(--color-border)",
              background: "var(--color-bg-secondary)",
              color: "var(--color-text-primary)",
              fontSize: "var(--text-sm)",
            }}
          >
            <option value="all">All Types</option>
            {graphData.stats.entity_types.map((type) => (
              <option key={type} value={type}>
                {type}
              </option>
            ))}
          </select>

          <div style={{ flex: 1 }} />

          <div
            style={{
              display: "flex",
              gap: 2,
              background: "var(--color-bg-tertiary)",
              borderRadius: "var(--radius-md)",
              padding: 2,
            }}
          >
            <button
              onClick={handleZoomOut}
              className="btn btn-secondary"
              style={{ padding: "var(--space-2)", minWidth: 36 }}
              title="Zoom Out"
            >
              <svg
                width="16"
                height="16"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2"
              >
                <circle cx="11" cy="11" r="8" />
                <line x1="21" y1="21" x2="16.65" y2="16.65" />
                <line x1="8" y1="11" x2="14" y2="11" />
              </svg>
            </button>
            <button
              onClick={handleZoomToFit}
              className="btn btn-secondary"
              style={{ padding: "var(--space-2)", minWidth: 36 }}
              title="Fit to View"
            >
              <svg
                width="16"
                height="16"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2"
              >
                <path d="M8 3H5a2 2 0 0 0-2 2v3m18 0V5a2 2 0 0 0-2-2h-3m0 18h3a2 2 0 0 0 2-2v-3M3 16v3a2 2 0 0 0 2 2h3" />
              </svg>
            </button>
            <button
              onClick={handleZoomIn}
              className="btn btn-secondary"
              style={{ padding: "var(--space-2)", minWidth: 36 }}
              title="Zoom In"
            >
              <svg
                width="16"
                height="16"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2"
              >
                <circle cx="11" cy="11" r="8" />
                <line x1="21" y1="21" x2="16.65" y2="16.65" />
                <line x1="11" y1="8" x2="11" y2="14" />
                <line x1="8" y1="11" x2="14" y2="11" />
              </svg>
            </button>
            <div
              style={{
                width: 1,
                background: "var(--color-border)",
                margin: "4px 2px",
              }}
            />
            <button
              onClick={handleToggleSimulation}
              className="btn btn-secondary"
              style={{ padding: "var(--space-2)", minWidth: 36 }}
              title={isSimulationRunning ? "Pause Physics" : "Resume Physics"}
            >
              {isSimulationRunning ? (
                <svg
                  width="16"
                  height="16"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2"
                >
                  <rect x="6" y="4" width="4" height="16" />
                  <rect x="14" y="4" width="4" height="16" />
                </svg>
              ) : (
                <svg
                  width="16"
                  height="16"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2"
                >
                  <polygon points="5 3 19 12 5 21 5 3" />
                </svg>
              )}
            </button>
            <div
              style={{
                width: 1,
                background: "var(--color-border)",
                margin: "4px 2px",
              }}
            />
            <button
              onClick={() => setIsDrawerOpen(!isDrawerOpen)}
              className="btn btn-secondary"
              style={{ padding: "var(--space-2)", minWidth: 36 }}
              title="Graph Configuration"
              type="button"
            >
              <svg
                width="16"
                height="16"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2"
              >
                <circle cx="12" cy="12" r="3" />
                <path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83-2.83l.06-.06A1.65 1.65 0 0 0 4.68 15a1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 2.83-2.83l.06.06A1.65 1.65 0 0 0 9 4.68a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 2.83l-.06.06A1.65 1.65 0 0 0 19.4 9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z" />
              </svg>
            </button>
          </div>
        </div>
      )}

      {/* Legend */}
      {graphData && graphData.stats.entity_types.length > 0 && (
        <div
          style={{
            display: "flex",
            gap: "var(--space-4)",
            marginBottom: "var(--space-4)",
            flexWrap: "wrap",
            padding: "var(--space-2) var(--space-3)",
            background: "var(--color-bg-tertiary)",
            borderRadius: "var(--radius-md)",
          }}
        >
          {graphData.stats.entity_types.map((type) => (
            <button
              key={type}
              onClick={() => setFilterType(filterType === type ? "all" : type)}
              style={{
                display: "flex",
                alignItems: "center",
                gap: 8,
                padding: "4px 8px",
                borderRadius: "var(--radius-sm)",
                border: "none",
                background:
                  filterType === type
                    ? getNodeColor(type) + "30"
                    : "transparent",
                cursor: "pointer",
              }}
            >
              <span
                style={{
                  width: 10,
                  height: 10,
                  borderRadius: "50%",
                  background: getNodeColor(type),
                  boxShadow: `0 0 6px ${getNodeColor(type)}60`,
                }}
              />
              <span
                style={{
                  fontSize: "var(--text-xs)",
                  color:
                    filterType === type
                      ? "var(--color-text-primary)"
                      : "var(--color-text-secondary)",
                  fontWeight: filterType === type ? 600 : 400,
                }}
              >
                {type}
              </span>
            </button>
          ))}
        </div>
      )}

      {currentGraphStatus === "disabled" && (
        <div
          className="card"
          style={{
            textAlign: "center",
            padding: "var(--space-8)",
            background: "rgba(245, 158, 11, 0.1)",
            marginBottom: "var(--space-4)",
          }}
        >
          <span className="badge badge-warning">Graph disabled</span>
          <p
            style={{
              color: "var(--color-text-secondary)",
              marginTop: "var(--space-3)",
            }}
          >
            Graph retrieval is disabled for this tenant or configuration.
          </p>
        </div>
      )}

      {/* Error State */}
      {backendUnavailable && currentGraphStatus !== "disabled" && (
        <div
          className="card"
          style={{
            textAlign: "center",
            padding: "var(--space-8)",
            background: "rgba(239, 68, 68, 0.1)",
          }}
        >
          <span className="badge badge-warning">Graph backend unavailable</span>
          <p style={{ color: "#ef4444", marginTop: "var(--space-3)" }}>
            {backendUnavailable}
          </p>
          <p
            style={{
              color: "var(--color-text-tertiary)",
              fontSize: "var(--text-sm)",
            }}
          >
            The dashboard did not receive usable graph data. Check the
            graph/database backend and retry.
          </p>
          <button
            onClick={loadGraph}
            className="btn btn-primary"
            style={{ marginTop: "var(--space-4)" }}
          >
            Retry
          </button>
        </div>
      )}

      {/* Loading State */}
      {(!isLoaded || loading) && !graphData && (
        <div
          className="card"
          style={{ textAlign: "center", padding: "var(--space-12)" }}
        >
          <div
            className="spinner"
            style={{ margin: "0 auto var(--space-4)" }}
          />
          <p>Loading knowledge graph...</p>
        </div>
      )}

      <section className="card" style={{ marginBottom: "var(--space-4)" }}>
        <div className="card-header">
          <div>
            <h3>Graph Operations</h3>
            <p style={{ fontSize: "var(--text-sm)" }}>
              Authenticated maintenance calls for provider readiness, provenance
              URL policy, temporal confidence, cascade records, and event
              replay.
            </p>
          </div>
          {operationResult && (
            <span
              className={`badge ${operationResult.status === "pass" || operationResult.status === "ready" ? "badge-success" : "badge-warning"}`}
            >
              {operationResult.operation}
            </span>
          )}
        </div>

        {operationError && (
          <div className="config-alert config-alert-error">
            {operationError}
          </div>
        )}

        <div
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(auto-fit, minmax(180px, 1fr))",
            gap: "var(--space-3)",
          }}
        >
          <div className="form-group">
            <label className="form-label" htmlFor="graph-op-url">
              Source URL(s)
            </label>
            <input
              id="graph-op-url"
              className="form-input"
              value={urlInput}
              onChange={(event) => setUrlInput(event.target.value)}
            />
          </div>
          <div className="form-group">
            <label className="form-label" htmlFor="graph-op-hosts">
              Allowed Host(s)
            </label>
            <input
              id="graph-op-hosts"
              className="form-input"
              value={allowHostsInput}
              onChange={(event) => setAllowHostsInput(event.target.value)}
            />
          </div>
          <div className="form-group">
            <label className="form-label" htmlFor="graph-op-fact">
              Fact ID
            </label>
            <input
              id="graph-op-fact"
              className="form-input"
              value={factId}
              onChange={(event) => setFactId(event.target.value)}
            />
          </div>
          <div className="form-group">
            <label className="form-label" htmlFor="graph-op-event">
              Event ID
            </label>
            <input
              id="graph-op-event"
              className="form-input"
              value={eventId}
              onChange={(event) => setEventId(event.target.value)}
            />
          </div>
          <div className="form-group">
            <label className="form-label" htmlFor="graph-op-topic">
              Topic ID
            </label>
            <input
              id="graph-op-topic"
              className="form-input"
              value={topicId}
              onChange={(event) => setTopicId(event.target.value)}
            />
          </div>
          <div className="form-group">
            <label className="form-label" htmlFor="graph-op-source">
              Source ID
            </label>
            <input
              id="graph-op-source"
              className="form-input"
              value={sourceId}
              onChange={(event) => setSourceId(event.target.value)}
            />
          </div>
          <div className="form-group">
            <label className="form-label" htmlFor="graph-op-cascade-trigger">
              Cascade Trigger
            </label>
            <input
              id="graph-op-cascade-trigger"
              className="form-input"
              value={cascadeTrigger}
              onChange={(event) => setCascadeTrigger(event.target.value)}
            />
          </div>
          <div className="form-group">
            <label className="form-label" htmlFor="graph-op-event-type">
              Graph Event Type
            </label>
            <input
              id="graph-op-event-type"
              className="form-input"
              value={graphEventType}
              onChange={(event) => setGraphEventType(event.target.value)}
            />
          </div>
          <div className="form-group">
            <label className="form-label" htmlFor="graph-op-info-type">
              Information Type
            </label>
            <select
              id="graph-op-info-type"
              className="form-input"
              value={informationType}
              onChange={(event) => setInformationType(event.target.value)}
            >
              <option value="structural">structural</option>
              <option value="policy">policy</option>
              <option value="market_data">market_data</option>
              <option value="breaking_news">breaking_news</option>
            </select>
          </div>
          <div className="form-group">
            <label className="form-label" htmlFor="graph-op-confidence">
              Confidence
            </label>
            <input
              id="graph-op-confidence"
              className="form-input"
              type="number"
              min="0"
              max="1"
              step="0.01"
              value={confidence}
              onChange={(event) => setConfidence(event.target.value)}
            />
          </div>
        </div>

        <div
          style={{
            display: "flex",
            gap: "var(--space-3)",
            flexWrap: "wrap",
            marginTop: "var(--space-3)",
          }}
        >
          <button
            type="button"
            className="btn btn-secondary"
            onClick={runProviderStatus}
            disabled={operationLoading}
          >
            Check Provider Status
          </button>
          <button
            type="button"
            className="btn btn-secondary"
            onClick={runUrlCheck}
            disabled={operationLoading}
          >
            Validate Provenance URL
          </button>
          <button
            type="button"
            className="btn btn-secondary"
            onClick={runTemporalDecay}
            disabled={operationLoading}
          >
            Apply Temporal Decay
          </button>
          <button
            type="button"
            className="btn btn-secondary"
            onClick={runCascade}
            disabled={operationLoading}
          >
            Run Cascade Re-evaluation
          </button>
          <button
            type="button"
            className="btn btn-secondary"
            onClick={runAppendEvent}
            disabled={operationLoading}
          >
            Append Graph Event
          </button>
          <button
            type="button"
            className="btn btn-secondary"
            onClick={runReplayEvents}
            disabled={operationLoading}
          >
            Replay Graph Events
          </button>
        </div>

        <pre
          className="analytics-result-json"
          style={{ marginTop: "var(--space-4)" }}
        >
          {formatOperationResult(operationResult)}
        </pre>
      </section>

      <GraphWriteQueuePanel />

      {/* Main Graph Container */}
      {!backendUnavailable &&
        currentGraphStatus !== "disabled" &&
        graphData && (
          <div style={{ display: "flex", gap: "var(--space-4)" }}>
            {/* Graph Canvas */}
            <div
              ref={containerRef}
              className="card"
              style={{
                flex: selectedNode ? "1 1 65%" : "1 1 100%",
                padding: 0,
                overflow: "hidden",
                background: config.backgroundColor,
                position: "relative",
                minHeight: 600,
                borderRadius: "var(--radius-lg)",
              }}
            >
              {filteredGraphData.nodes.length > 0 ? (
                <ForceGraph2D
                  ref={graphRef}
                  graphData={filteredGraphData}
                  width={graphWidth}
                  height={Math.max(600, dimensions.height)}

                  nodeId="id"
                  nodeLabel={() => ""}
                  nodeCanvasObject={drawNode}
                  nodePointerAreaPaint={nodePointerAreaPaint}

                  linkSource="source"
                  linkTarget="target"
                  linkColor={() =>
                    hexToRgba(config.linkColor, config.linkOpacity)
                  }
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

                  onNodeClick={handleNodeClick}
                  onNodeHover={handleNodeHover}
                  onBackgroundClick={() => {
                    if (selectedNode) handleCloseDetails();
                  }}
                />
              ) : (
                <div
                  style={{
                    display: "flex",
                    flexDirection: "column",
                    alignItems: "center",
                    justifyContent: "center",
                    height: 600,
                    color: "var(--color-text-tertiary)",
                  }}
                >
                  <svg
                    width="64"
                    height="64"
                    viewBox="0 0 24 24"
                    fill="none"
                    stroke="currentColor"
                    strokeWidth="1"
                    style={{ marginBottom: 16, opacity: 0.5 }}
                  >
                    <circle cx="12" cy="12" r="3" />
                    <circle cx="19" cy="5" r="2" />
                    <circle cx="5" cy="19" r="2" />
                    <line x1="14" y1="10" x2="17" y2="7" />
                    <line x1="10" y1="14" x2="7" y2="17" />
                  </svg>
                  <p>No entities match your filter criteria</p>
                </div>
              )}

              {loading && (
                <div
                  style={{
                    position: "absolute",
                    top: 12,
                    left: 12,
                    background: "rgba(0,0,0,0.7)",
                    padding: "8px 12px",
                    borderRadius: "var(--radius-md)",
                    fontSize: "var(--text-xs)",
                    color: "var(--color-text-secondary)",
                    display: "flex",
                    alignItems: "center",
                    gap: 8,
                  }}
                >
                  <div className="spinner" style={{ width: 12, height: 12 }} />
                  Updating...
                </div>
              )}
            </div>

            {/* Detail Panel */}
            {selectedNode && (
              <div
                className="card"
                style={{ flex: "0 0 33%", maxHeight: 700, overflow: "auto" }}
              >
                <div
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    alignItems: "flex-start",
                    marginBottom: "var(--space-4)",
                    paddingBottom: "var(--space-3)",
                    borderBottom: "1px solid var(--color-border)",
                  }}
                >
                  <div>
                    <h3
                      style={{
                        margin: 0,
                        fontSize: "var(--text-lg)",
                        marginBottom: 8,
                      }}
                    >
                      {selectedNode.name}
                    </h3>
                    <span
                      style={{
                        display: "inline-block",
                        padding: "4px 10px",
                        borderRadius: "var(--radius-full)",
                        background: getNodeColor(selectedNode.type) + "25",
                        color: getNodeColor(selectedNode.type),
                        fontSize: "var(--text-xs)",
                        fontWeight: 600,
                        border: `1px solid ${getNodeColor(selectedNode.type)}40`,
                      }}
                    >
                      {selectedNode.type}
                    </span>
                  </div>
                  <button
                    onClick={handleCloseDetails}
                    style={{
                      background: "var(--color-bg-tertiary)",
                      border: "none",
                      cursor: "pointer",
                      padding: 8,
                      borderRadius: "var(--radius-sm)",
                      color: "var(--color-text-secondary)",
                    }}
                  >
                    <svg
                      width="18"
                      height="18"
                      viewBox="0 0 24 24"
                      fill="none"
                      stroke="currentColor"
                      strokeWidth="2"
                    >
                      <line x1="18" y1="6" x2="6" y2="18" />
                      <line x1="6" y1="6" x2="18" y2="18" />
                    </svg>
                  </button>
                </div>

                {loadingDetails && (
                  <div
                    style={{ textAlign: "center", padding: "var(--space-8)" }}
                  >
                    <div className="spinner" style={{ margin: "0 auto" }} />
                  </div>
                )}

                {!loadingDetails && entityDetails && (
                  <div>
                    <div
                      style={{
                        display: "grid",
                        gridTemplateColumns: "repeat(3, 1fr)",
                        gap: 8,
                        marginBottom: 20,
                      }}
                    >
                      {[
                        {
                          label: "Mentions",
                          value: entityDetails.stats.mention_count,
                          color: "#3B82F6",
                        },
                        {
                          label: "Outgoing",
                          value: entityDetails.stats.outgoing_relations,
                          color: "#10B981",
                        },
                        {
                          label: "Incoming",
                          value: entityDetails.stats.incoming_relations,
                          color: "#F59E0B",
                        },
                      ].map((stat) => (
                        <div
                          key={stat.label}
                          style={{
                            textAlign: "center",
                            padding: 12,
                            background: "var(--color-bg-tertiary)",
                            borderRadius: "var(--radius-md)",
                            border: "1px solid var(--color-border)",
                          }}
                        >
                          <div
                            style={{
                              fontSize: "var(--text-xl)",
                              fontWeight: 700,
                              color: stat.color,
                              marginBottom: 4,
                            }}
                          >
                            {stat.value}
                          </div>
                          <div
                            style={{
                              fontSize: "var(--text-xs)",
                              color: "var(--color-text-tertiary)",
                              textTransform: "uppercase",
                              letterSpacing: "0.05em",
                            }}
                          >
                            {stat.label}
                          </div>
                        </div>
                      ))}
                    </div>

                    {(entityDetails.relations.outgoing.length > 0 ||
                      entityDetails.relations.incoming.length > 0) && (
                      <div style={{ marginBottom: 20 }}>
                        <h4
                          style={{
                            fontSize: "var(--text-sm)",
                            marginBottom: 12,
                            color: "var(--color-text-secondary)",
                            textTransform: "uppercase",
                            letterSpacing: "0.05em",
                          }}
                        >
                          Relationships
                        </h4>
                        <div style={{ maxHeight: 200, overflow: "auto" }}>
                          {entityDetails.relations.outgoing.map((rel) => (
                            <div
                              key={rel.id}
                              style={{
                                fontSize: "var(--text-sm)",
                                padding: "8px 12px",
                                marginBottom: 4,
                                background: "var(--color-bg-tertiary)",
                                borderRadius: "var(--radius-sm)",
                                display: "flex",
                                alignItems: "center",
                                gap: 8,
                              }}
                            >
                              <span style={{ color: "#10B981" }}>→</span>
                              <span
                                style={{
                                  flex: 1,
                                  color: getNodeColor(
                                    rel.target?.type || "DEFAULT",
                                  ),
                                  fontWeight: 500,
                                }}
                              >
                                {rel.target?.name || "Unknown"}
                              </span>
                              <span
                                style={{
                                  fontSize: "var(--text-xs)",
                                  color: "var(--color-text-tertiary)",
                                  background: "var(--color-bg-secondary)",
                                  padding: "2px 6px",
                                  borderRadius: "var(--radius-sm)",
                                }}
                              >
                                {rel.type}
                              </span>
                              {relationBadges(rel).map((badge) => (
                                <span
                                  key={badge}
                                  style={{
                                    fontSize: "var(--text-xs)",
                                    color: "var(--color-text-tertiary)",
                                  }}
                                >
                                  {badge}
                                </span>
                              ))}
                            </div>
                          ))}
                          {entityDetails.relations.incoming.map((rel) => (
                            <div
                              key={rel.id}
                              style={{
                                fontSize: "var(--text-sm)",
                                padding: "8px 12px",
                                marginBottom: 4,
                                background: "var(--color-bg-tertiary)",
                                borderRadius: "var(--radius-sm)",
                                display: "flex",
                                alignItems: "center",
                                gap: 8,
                              }}
                            >
                              <span style={{ color: "#F59E0B" }}>←</span>
                              <span
                                style={{
                                  flex: 1,
                                  color: getNodeColor(
                                    rel.source?.type || "DEFAULT",
                                  ),
                                  fontWeight: 500,
                                }}
                              >
                                {rel.source?.name || "Unknown"}
                              </span>
                              <span
                                style={{
                                  fontSize: "var(--text-xs)",
                                  color: "var(--color-text-tertiary)",
                                  background: "var(--color-bg-secondary)",
                                  padding: "2px 6px",
                                  borderRadius: "var(--radius-sm)",
                                }}
                              >
                                {rel.type}
                              </span>
                              {relationBadges(rel).map((badge) => (
                                <span
                                  key={badge}
                                  style={{
                                    fontSize: "var(--text-xs)",
                                    color: "var(--color-text-tertiary)",
                                  }}
                                >
                                  {badge}
                                </span>
                              ))}
                            </div>
                          ))}
                        </div>
                      </div>
                    )}

                    {entityDetails.mentions.length > 0 && (
                      <div>
                        <h4
                          style={{
                            fontSize: "var(--text-sm)",
                            marginBottom: 12,
                            color: "var(--color-text-secondary)",
                            textTransform: "uppercase",
                            letterSpacing: "0.05em",
                          }}
                        >
                          Document Mentions
                        </h4>
                        <div style={{ maxHeight: 250, overflow: "auto" }}>
                          {entityDetails.mentions.map((mention, idx) => (
                            <div
                              key={idx}
                              style={{
                                fontSize: "var(--text-sm)",
                                padding: 12,
                                marginBottom: 8,
                                background: "var(--color-bg-tertiary)",
                                borderRadius: "var(--radius-md)",
                                borderLeft:
                                  "3px solid var(--color-accent-primary)",
                              }}
                            >
                              <div
                                style={{
                                  color: "var(--color-text-tertiary)",
                                  marginBottom: 8,
                                  fontSize: "var(--text-xs)",
                                  fontWeight: 500,
                                }}
                              >
                                {mention.document}
                                {mentionDetail(mention) && (
                                  <span> · {mentionDetail(mention)}</span>
                                )}
                              </div>
                              <div
                                style={{
                                  color: "var(--color-text-secondary)",
                                  lineHeight: 1.5,
                                }}
                              >
                                "{mention.text_snippet}"
                              </div>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                )}

                {!loadingDetails && !entityDetails && (
                  <p
                    style={{
                      color: "var(--color-text-tertiary)",
                      textAlign: "center",
                      padding: 16,
                    }}
                  >
                    No details available for this entity.
                  </p>
                )}
              </div>
            )}
          </div>
        )}

      {/* Empty State */}
      {!loading && !error && graphData && currentGraphStatus === "empty" && (
        <div
          className="card"
          style={{ textAlign: "center", padding: "var(--space-12)" }}
        >
          <svg
            width="64"
            height="64"
            viewBox="0 0 24 24"
            fill="none"
            stroke="var(--color-text-tertiary)"
            strokeWidth="1"
            style={{ margin: "0 auto 16px" }}
          >
            <circle cx="12" cy="12" r="3" />
            <circle cx="19" cy="5" r="2" />
            <circle cx="5" cy="19" r="2" />
            <line x1="14" y1="10" x2="17" y2="7" />
            <line x1="10" y1="14" x2="7" y2="17" />
          </svg>
          <h3>No Graph Data Yet</h3>
          <p
            style={{
              color: "var(--color-text-secondary)",
              maxWidth: 400,
              margin: "0 auto",
            }}
          >
            Upload documents and enable entity extraction to build your
            knowledge graph visualization.
          </p>
        </div>
      )}

      <GraphConfigDrawer
        isOpen={isDrawerOpen}
        onClose={() => setIsDrawerOpen(false)}
        config={config}
        onConfigChange={(partial: Partial<GraphConfig>) => setConfig(partial)}
        onPresetSelect={(name: string) => setPreset(name)}
        onResetToDefaults={resetToDefaults}
      />
    </div>
  );
}
