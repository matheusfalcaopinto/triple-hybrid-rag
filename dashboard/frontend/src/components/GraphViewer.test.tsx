import { fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { GraphViewer } from "./GraphViewer";

const graphState = {
  data: {
    nodes: [] as Array<Record<string, unknown>>,
    edges: [] as Array<Record<string, unknown>>,
    stats: {
      total_entities: 0,
      total_relations: 0,
      entity_types: [] as string[],
    },
    metadata: {} as Record<string, unknown>,
    error: null as string | null,
  },
  details: null as Record<string, unknown> | null,
  error: null as string | null,
};

vi.mock("react-force-graph-2d", () => ({
  default: ({
    graphData,
    onNodeClick,
  }: {
    graphData: { nodes: Array<Record<string, unknown>> };
    onNodeClick?: (node: Record<string, unknown>) => void;
  }) => (
    <div data-testid="force-graph">
      {graphData.nodes.map((node) => (
        <button
          key={String(node.id)}
          type="button"
          onClick={() => onNodeClick?.(node)}
        >
          graph-node-{String(node.id)}
        </button>
      ))}
    </div>
  ),
}));

vi.mock("../hooks/useGraphConfig", () => ({
  useGraphConfig: () => ({
    config: {
      baseRadius: 4,
      radiusScale: 1,
      maxRadius: 20,
      showLabels: true,
      labelThreshold: 0.8,
      fontSize: 12,
      backgroundColor: "#000",
      linkColor: "#fff",
      linkOpacity: 0.5,
      linkWidth: 1,
      arrowLength: 4,
      arrowRelPos: 1,
      arrowColor: "#fff",
      arrowOpacity: 0.5,
      linkCurvature: 0,
      alphaDecay: 0.05,
      velocityDecay: 0.4,
      cooldownTicks: 1,
      warmupTicks: 1,
      enableNodeDrag: true,
      enableZoom: true,
      enablePan: true,
      minZoom: 0.2,
      maxZoom: 4,
    },
    setConfig: vi.fn(),
    setPreset: vi.fn(),
    resetToDefaults: vi.fn(),
    isLoaded: true,
  }),
}));

vi.mock("./GraphConfigDrawer", () => ({ default: () => null }));
vi.mock("./GraphWriteQueuePanel", () => ({ GraphWriteQueuePanel: () => null }));
vi.mock("../hooks/useApi", () => ({
  useGraph: () => ({
    loading: false,
    error: graphState.error,
    getGraphData: vi.fn(async () => graphState.data),
    getEntityDetails: vi.fn(async () => graphState.details),
  }),
  useGraphOperations: () => ({
    loading: false,
    error: null,
    getProviderStatus: vi.fn(),
    checkProvenanceUrls: vi.fn(),
    cascadeReevaluate: vi.fn(),
    applyTemporalDecay: vi.fn(),
    appendGraphEvent: vi.fn(),
    replayGraphEvents: vi.fn(),
  }),
}));

beforeEach(() => {
  graphState.error = null;
  graphState.details = null;
  graphState.data = {
    nodes: [],
    edges: [],
    stats: { total_entities: 0, total_relations: 0, entity_types: [] },
    metadata: {},
    error: null,
  };
});

afterEach(() => {
  vi.clearAllMocks();
});

describe("GraphViewer status and provenance display", () => {
  it("distinguishes disabled graph state from empty graph data", async () => {
    graphState.data.metadata = { graph_status: "disabled" };

    render(<GraphViewer />);

    expect(await screen.findByText("Graph disabled")).toBeTruthy();
    expect(screen.queryByText("No Graph Data Yet")).toBeNull();
  });

  it("shows empty graph data separately from backend errors", async () => {
    graphState.data.metadata = { graph_status: "empty" };

    render(<GraphViewer />);

    expect(await screen.findByText("No Graph Data Yet")).toBeTruthy();
    expect(screen.queryByText("Graph backend unavailable")).toBeNull();
  });

  it("renders relation source status and mention occurrence context in entity details", async () => {
    graphState.data = {
      nodes: [
        { id: "entity-1", name: "Entity One", type: "PERSON", mentions: 1 },
      ],
      edges: [],
      stats: {
        total_entities: 1,
        total_relations: 0,
        entity_types: ["PERSON"],
      },
      metadata: { graph_status: "ok" },
      error: null,
    };
    graphState.details = {
      entity: { id: "entity-1", name: "Entity One", type: "PERSON" },
      stats: { mention_count: 1, outgoing_relations: 1, incoming_relations: 0 },
      mentions: [
        {
          document: "doc-1",
          text_snippet: "Entity mention snippet",
          occurrence_id: "occ-1",
          page: 4,
          chunk_id: "chunk-1",
        },
      ],
      relations: {
        outgoing: [
          {
            id: "rel-1",
            type: "works_with",
            target: { name: "Target", type: "ORGANIZATION" },
            source_count: 1,
            publication_status: "published",
          },
        ],
        incoming: [],
      },
    };

    render(<GraphViewer />);
    fireEvent.click(await screen.findByText("graph-node-entity-1"));

    expect(
      await screen.findByText(/page 4 · occurrence occ-1 · chunk chunk-1/i),
    ).toBeTruthy();
    expect(screen.getByText("1 source(s)")).toBeTruthy();
    expect(screen.getByText("published")).toBeTruthy();
  });
});
