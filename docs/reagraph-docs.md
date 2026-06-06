# Reagraph — Complete Documentation

> WebGL Node-based Graph Visualization for React. Version: 4.24.2
> Source: https://github.com/reaviz/reagraph | Docs: https://reagraph.dev | License: Apache-2.0

---

## Table of Contents

1. [Overview](#overview)
2. [Installation](#installation)
3. [Basic Usage](#basic-usage)
4. [NextJS Setup](#nextjs-setup)
5. [Data Shapes](#data-shapes)
6. [Layouts](#layouts)
7. [Sizing](#sizing)
8. [Theme System](#theme-system)
9. [Event System](#event-system)
10. [Selection](#selection)
11. [Camera Controls](#camera-controls)
12. [Clustering](#clustering)
13. [Collapse (Expand/Collapse Nodes)](#collapse)
14. [Context Menu](#context-menu)
15. [Aggregate Edges](#aggregate-edges)
16. [Custom Nodes](#custom-nodes)
17. [Custom Scenes](#custom-scenes)
18. [Custom Layout](#custom-layout)
19. [Export as Image](#export-as-image)
20. [Hotkeys](#hotkeys)
21. [API Reference — GraphCanvas Props](#api-reference--graphcanvas-props)
22. [API Reference — GraphCanvasRef Methods](#api-reference--graphcanvasref-methods)
23. [Advanced Patterns](#advanced-patterns)
24. [Performance Optimization](#performance-optimization)
25. [Troubleshooting](#troubleshooting)
26. [Migration Guide](#migration-guide)
27. [FAQ](#faq)

---

## Overview

Reagraph is a high-performance WebGL-based network graph visualization library for React. Built on top of `react-three-fiber` and `Three.js`, it provides a powerful and flexible system for rendering and interacting with graph data.

### Key Features

- **WebGL Rendering** — GPU-accelerated, smooth performance with large datasets
- **2D/3D Support** — Seamlessly switch between 2D and 3D layouts
- **Multiple Layouts** — 10+ built-in layout algorithms plus custom layout support
- **Rich Interactions** — Dragging, selection, lasso, context menus, and more
- **Clustering** — Group related nodes with visual clusters
- **Animations** — Smooth transitions and physics-based animations
- **Theming** — Full control over colors, sizes, and visual styles (light/dark themes built-in)
- **TypeScript** — Full type safety and IDE support
- **Extensible** — Custom node/edge renderers and layouts
- **Path Finding** between nodes
- **Radial Context Menu** built-in
- **Edge Aggregation** for cleaner visualizations
- **Export as Image**

### Architecture

Reagraph follows a layered architecture:

1. **GraphCanvas** — High-level component combining all features
2. **GraphScene** — Core rendering logic and graph management
3. **Layout System** — Pluggable layout algorithms (uses Graphology under the hood)
4. **Sizing System** — Node sizing strategies (PageRank, Centrality, Attribute)
5. **Interaction Layer** — Mouse/touch events and controls
6. **Theme System** — Visual customization

**Rendering Pipeline:**
1. Data ingestion (nodes/edges) → 2. Graph construction (Graphology) → 3. Layout calculation → 4. Size calculation → 5. WebGL rendering → 6. Event handling

---

## Installation

```bash
npm install reagraph --save
# or
yarn add reagraph
```

### Peer Dependencies

- React v16+
- ReactDOM

React Native is **not** supported.

### TypeScript Setup

Reagraph includes TypeScript definitions out of the box.

```json
{
  "compilerOptions": {
    "jsx": "react",
    "esModuleInterop": true,
    "skipLibCheck": true
  }
}
```

---

## Basic Usage

```tsx
import { GraphCanvas } from 'reagraph';

const nodes = [
  { id: '1', label: '1' },
  { id: '2', label: '2' }
];

const edges = [
  { source: '1', target: '2', id: '1-2', label: '1-2' }
];

export const MyGraph = () => (
  <GraphCanvas nodes={nodes} edges={edges} />
);
```

The `GraphCanvas` component requires a container with explicit dimensions:

```tsx
<div style={{ position: 'fixed', width: '75%', height: '75%' }}>
  <GraphCanvas nodes={nodes} edges={edges} />
</div>
```

---

## NextJS Setup

Use the `use client` directive and `dynamic` import for SSR compatibility:

```tsx
'use client';
import dynamic from 'next/dynamic';

const GraphCanvas = dynamic(
  () => import('reagraph').then((mod) => mod.GraphCanvas),
  { ssr: false }
);

export const SimpleGraph = () => (
  <div className="h-[300px] w-full relative">
    <GraphCanvas
      labelType="all"
      nodes={[
        { id: 'n-1', label: '1' },
        { id: 'n-2', label: '2' },
      ]}
      edges={[
        { id: '1->2', source: 'n-1', target: 'n-2', label: 'Edge 1-2' },
      ]}
    />
  </div>
);
```

---

## Data Shapes

### GraphNode

```typescript
interface GraphNode {
  id: string;                    // Required. Unique identifier
  label?: string;                // Primary label text
  subLabel?: string;             // Secondary label text
  labelVisible?: boolean;        // Force label visibility
  size?: number;                 // Node size (overrides sizing strategy)
  fill?: string;                 // Fill color (CSS color string)
  icon?: string;                 // URL to icon image
  parents?: string[];            // Parent node IDs for hierarchical layouts
  cluster?: string;              // Cluster group ID
  data?: any;                    // Custom data attached to node
}
```

### GraphEdge

```typescript
interface GraphEdge {
  id: string;                    // Required. Unique identifier
  source: string;                // Required. Source node ID
  target: string;                // Required. Target node ID
  label?: string;                // Primary label text
  subLabel?: string;             // Secondary label text
  labelVisible?: boolean;        // Force label visibility
  subLabelPlacement?: 'below' | 'above';  // SubLabel position
  size?: number;                 // Edge width
  fill?: string;                 // Edge color (CSS color string)
  data?: any;                    // Custom data attached to edge
}
```

---

## Layouts

Reagraph supports the following layout types via the `layoutType` prop:

| Layout Type | Prop Value | Description |
|---|---|---|
| Force Directed 2D | `forceDirected2d` | Standard 2D force-directed (d3-force-3d). Most common. |
| Force Directed 3D | `forceDirected3d` | Same as 2D but with a third dimension. Good for large graphs. |
| Circular 2D | `circular2d` | Nodes arranged in a circle. |
| Concentric 2D | `concentric2d` | Concentric circles based on `data.level`. |
| Concentric 3D | `concentric3d` | Same as concentric 2D but on spheres. |
| Tree Top-Down 2D | `treeTd2d` | Tree layout, top-down. |
| Tree Left-Right 2D | `treeLr2d` | Tree layout, left-right. |
| Tree Top-Down 3D | `treeTd3d` | Tree layout in 3D. |
| Radial Out 2D | `radialOut2d` | Radial tree layout in 2D. |
| Radial Out 3D | `radialOut3d` | Radial tree layout in 3D. |
| Hierarchical Top-Down | `hierarchicalTd` | d3-hierarchy based, top-down. |
| Hierarchical Left-Right | `hierarchicalLr` | d3-hierarchy based, left-right. |
| No Overlap | `nooverlap` | graphology-layout-noverlap. |
| ForceAtlas2 | `forceatlas2` | graphology-layout-forceatlas2. |
| Custom | `custom` | Your own layout function. |

### Layout Overrides

Use `layoutOverrides` prop to customize layout behavior.

#### Force Directed Overrides

```typescript
interface ForceDirectedLayoutInputs {
  centerInertia?: number;          // Default: 1
  dimensions?: number;             // 2 or 3
  mode?: DagMode;
  linkDistance?: number;
  nodeStrength?: number;
  clusterStrength?: number;
  clusterType?: 'force' | 'treemap';
  nodeLevelRatio?: number;
  linkStrengthInterCluster?: number;
  linkStrengthIntraCluster?: number;
  forceLinkDistance?: number;
  forceLinkStrength?: number;
  forceCharge?: number;
}
```

#### Circular Overrides

```typescript
interface CircularLayoutInputs {
  radius: 300;
}
```

#### Concentric Overrides

```typescript
interface ConcentricLayoutInputs {
  radius: number;                  // Base radius of innermost circle
  concentricSpacing?: number;      // Distance between circles
}
```

#### Hierarchical Overrides

```typescript
interface HierarchicalLayoutInputs {
  mode?: 'td' | 'lr';             // Direction. Default 'td'
  nodeSeparation?: number;         // Distance factor. Default 1
  nodeSize?: [number, number];     // Default [50, 50]
}
```

#### No Overlap Overrides

```typescript
interface NoOverlapLayoutInputs {
  gridSize?: number;       // Default 20
  ratio?: number;          // Default 10
  maxIterations?: number;  // Default 50
  margin?: number;         // Default 10
}
```

#### ForceAtlas2 Overrides

```typescript
interface ForceAtlas2LayoutInputs {
  adjustSizes?: boolean;
  barnesHutOptimize?: boolean;
  barnesHutTheta?: number;         // Default 0.5
  edgeWeightInfluence?: number;    // Default 1
  gravity?: number;                // Default 10
  linLogMode?: boolean;
  outboundAttractionDistribution?: boolean;
  scalingRatio?: number;           // Default 100
  slowDown?: number;               // Default 1
  strongGravityMode?: boolean;
  iterations?: number;             // Default 50
}
```

### Position Overrides

Override node positions in any layout:

```typescript
<GraphCanvas
  layoutOverrides={{
    getNodePosition: (id: string, { nodes, edges, graph, drags }: NodePositionArgs) => {
      const dragPosition = drags?.[id]?.position;
      if (dragPosition) return dragPosition;
      // Custom logic...
      return { x: 0, y: 0, z: 0 };
    }
  }}
/>
```

---

## Sizing

Reagraph supports dynamic node sizing via the `sizingType` prop:

| Sizing Type | Prop Value | Description |
|---|---|---|
| Default | `default` / `none` | All nodes use `defaultNodeSize` |
| Page Rank | `pagerank` | Sized by PageRank (graphology-metrics) |
| Centrality | `centrality` | Sized by degree centrality (graphology-metrics) |
| Attribute | `attribute` | Sized by a custom node attribute |

### Attribute-based Sizing

```tsx
<GraphCanvas
  sizingType="attribute"
  sizingAttribute="importance"
  defaultNodeSize={7}
  minNodeSize={3}
  maxNodeSize={20}
  nodes={[
    { id: '1', label: 'Node 1', data: { importance: 10 } },
    { id: '2', label: 'Node 2', data: { importance: 5 } }
  ]}
/>
```

### PageRank / Centrality Sizing

```tsx
<GraphCanvas sizingType="pagerank" />
<GraphCanvas sizingType="centrality" />
```

---

## Theme System

Reagraph includes light and dark themes. Customize via the `theme` prop.

### Theme Interface

```typescript
interface Theme {
  canvas: {
    background: ColorRepresentation;
    fog?: ColorRepresentation | null;
  };
  node: {
    fill: ColorRepresentation;
    activeFill: ColorRepresentation;
    opacity: number;
    selectedOpacity: number;
    inactiveOpacity: number;
    label: {
      color: ColorRepresentation;
      stroke?: ColorRepresentation;
      activeColor: ColorRepresentation;
    };
    subLabel?: {
      color: ColorRepresentation;
      stroke?: ColorRepresentation;
      activeColor: ColorRepresentation;
    };
  };
  ring: {
    fill: ColorRepresentation;
    activeFill: ColorRepresentation;
  };
  edge: {
    fill: ColorRepresentation;
    activeFill: ColorRepresentation;
    opacity: number;
    selectedOpacity: number;
    inactiveOpacity: number;
    label: {
      color: ColorRepresentation;
      stroke?: ColorRepresentation;
      activeColor: ColorRepresentation;
      fontSize?: number;
    };
    subLabel?: {
      color: ColorRepresentation;
      stroke?: ColorRepresentation;
      activeColor: ColorRepresentation;
      fontSize?: number;
    };
  };
  arrow: {
    fill: ColorRepresentation;
    activeFill: ColorRepresentation;
  };
  lasso: {
    background: string;
    border: string;
  };
  cluster?: {
    stroke?: ColorRepresentation;
    fill?: ColorRepresentation;
    opacity?: number;
    selectedOpacity?: number;
    inactiveOpacity?: number;
    label?: {
      stroke?: ColorRepresentation;
      color: ColorRepresentation;
      fontSize?: number;
      offset?: [number, number, number];
    };
  };
}
```

### Extending Built-in Themes

```tsx
import { GraphCanvas, lightTheme } from 'reagraph';

const myTheme = {
  ...lightTheme,
  node: {
    ...lightTheme.node,
    fill: '#000'
  }
};

<GraphCanvas theme={myTheme} />
```

### Light Theme (Reference)

```typescript
export const lightTheme: Theme = {
  canvas: { background: '#fff', fog: '#fff' },
  node: {
    fill: '#7CA0AB',
    activeFill: '#1DE9AC',
    opacity: 1,
    selectedOpacity: 1,
    inactiveOpacity: 0.2,
    label: { color: '#2A6475', stroke: '#fff', activeColor: '#1DE9AC' },
    subLabel: { color: '#2A6475', stroke: '#eee', activeColor: '#1DE9AC' }
  },
  lasso: { border: '1px solid #55aaff', background: 'rgba(75, 160, 255, 0.1)' },
  ring: { fill: '#D8E6EA', activeFill: '#1DE9AC' },
  edge: {
    fill: '#D8E6EA',
    activeFill: '#1DE9AC',
    opacity: 1,
    selectedOpacity: 1,
    inactiveOpacity: 0.1,
    label: { stroke: '#fff', color: '#2A6475', activeColor: '#1DE9AC' }
  },
  arrow: { fill: '#D8E6EA', activeFill: '#1DE9AC' },
  cluster: {
    stroke: '#D8E6EA',
    opacity: 1,
    selectedOpacity: 1,
    inactiveOpacity: 0.1,
    label: { stroke: '#fff', color: '#2A6475' }
  }
};
```

Note: Opacity fields are numbers between 0 and 1.

---

## Event System

### Node Events

```tsx
<GraphCanvas
  onNodeClick={(node: InternalGraphNode, props?: CollapseProps, event?: ThreeEvent<MouseEvent>) => {}}
  onNodeDoubleClick={(node: InternalGraphNode, event: ThreeEvent<MouseEvent>) => {}}
  onNodeContextMenu={(node: InternalGraphNode, props?: NodeContextMenuProps) => {}}
  onNodePointerOver={(node: InternalGraphNode, event: ThreeEvent<PointerEvent>) => {}}
  onNodePointerOut={(node: InternalGraphNode, event: ThreeEvent<PointerEvent>) => {}}
  onNodeDragged={(node: InternalGraphNode) => {}}
/>
```

### Edge Events

```tsx
<GraphCanvas
  onEdgeClick={(edge: InternalGraphEdge, event?: ThreeEvent<MouseEvent>) => {}}
  onEdgeContextMenu={(edge?: InternalGraphEdge) => {}}
  onEdgePointerOver={(edge: InternalGraphEdge, event?: ThreeEvent<PointerEvent>) => {}}
  onEdgePointerOut={(edge: InternalGraphEdge, event?: ThreeEvent<PointerEvent>) => {}}
/>
```

### Canvas Events

```tsx
<GraphCanvas
  onCanvasClick={(event: MouseEvent) => {}}
  onLasso={(selections: string[]) => {}}
  onLassoEnd={(selections: string[]) => {}}
/>
```

### Cluster Events

```tsx
<GraphCanvas
  onClusterClick={(cluster: ClusterEventArgs, event: ThreeEvent<MouseEvent>) => {}}
  onClusterPointerOver={(cluster: ClusterEventArgs, event: ThreeEvent<PointerEvent>) => {}}
  onClusterPointerOut={(cluster: ClusterEventArgs, event: ThreeEvent<PointerEvent>) => {}}
  onClusterDragged={(cluster: ClusterEventArgs) => {}}
/>
```

---

## Selection

### Using `useSelection` Hook (Recommended)

```tsx
import { GraphCanvas, GraphCanvasRef, useSelection } from 'reagraph';

export const App = () => {
  const graphRef = useRef<GraphCanvasRef | null>(null);
  const { selections, actives, onNodeClick, onCanvasClick } = useSelection({
    ref: graphRef,
    nodes: myNodes,
    edges: myEdges,
    // Optional:
    type: 'multi',                   // 'single' | 'multi' | 'multiModifier'
    pathSelectionType: 'all',        // 'direct' | 'out' | 'in' | 'all'
    focusOnSelect: true,             // boolean | 'singleOnly'
    hotkeys: ['selectAll', 'deselect', 'delete'],
    onSelection: (ids) => console.log('Selected:', ids),
  });

  return (
    <GraphCanvas
      ref={graphRef}
      nodes={myNodes}
      edges={myEdges}
      selections={selections}
      actives={actives}
      onCanvasClick={onCanvasClick}
      onNodeClick={onNodeClick}
    />
  );
};
```

**Built-in Hotkeys (via useSelection):**
- `Ctrl/Cmd + A` — Select all nodes
- `Escape` — Deselect all
- `Ctrl/Cmd + Click` — Toggle node selection

**Returned Methods:**
- `selections: string[]` — Current selection IDs
- `actives: string[]` — Active (highlighted) IDs around selection
- `clearSelections(value?: string[])` — Clear or set selections
- `addSelection(id)` / `removeSelection(id)` / `toggleSelection(id)`
- `setSelections(ids)` — Replace selections
- `selectNodePaths(source, target)` — Find & select paths between two nodes

### Manual Selection

```tsx
<GraphCanvas selections={['node-id-1', 'node-id-2']} />
```

---

## Camera Controls

Access camera controls via `GraphCanvasRef`:

```tsx
const graphRef = useRef<GraphCanvasRef | null>(null);
<GraphCanvas ref={graphRef} ... />
```

### Methods

| Method | Description |
|---|---|
| `fitNodesInView(ids?)` | Fit all (or specific) nodes in camera view |
| `centerGraph(ids?)` | Center camera on all (or specific) nodes without changing zoom |
| `zoomIn()` | Zoom in |
| `zoomOut()` | Zoom out |
| `dollyIn()` | Move camera closer |
| `dollyOut()` | Move camera further |
| `panUp()` / `panDown()` / `panLeft()` / `panRight()` | Pan camera |
| `resetCamera()` | Reset camera to default position |

### Camera Modes

```tsx
<GraphCanvas cameraMode="pan" />     // Default — drag to pan
<GraphCanvas cameraMode="rotate" />  // Drag to rotate (3D)
<GraphCanvas cameraMode="orbit" />   // Orbit controls
```

### Example: Fit View on Node Changes

```tsx
useEffect(() => {
  graphRef.current?.fitNodesInView();
}, [nodes]);
```

---

## Clustering

Clustering groups nodes visually. Only available on force-directed layouts. Uses `d3-force-cluster-3d`.

```tsx
const nodes = [
  { id: '1', label: 'Tesla', data: { category: 'EV' } },
  { id: '2', label: 'C8', data: { category: 'ICE' } }
];

<GraphCanvas
  nodes={nodes}
  edges={[]}
  clusterAttribute="category"
/>
```

### Cluster Styling

```typescript
const myTheme = {
  // ...
  cluster: {
    stroke: '#474B56',       // Pass null to hide stroke
    label: {
      stroke: '#1E2026',
      color: '#ACBAC7'
    }                        // Pass null to hide labels
  }
};
```

---

## Collapse

Expand/collapse nodes and their edges:

```tsx
const [collapsed, setCollapsed] = useState<string[]>([]);

<GraphCanvas collapsedNodeIds={collapsed} nodes={nodes} edges={edges} />
```

### Using `useCollapse` Hook

```tsx
const { getExpandPathIds } = useCollapse({ collapsedNodeIds, nodes, edges });

function onExpandClick() {
  setCollapsedNodeIds(getExpandPathIds('some-node-id'));
}
```

---

## Context Menu

### Radial Menu

First, define CSS variables:

```css
body {
  --radial-menu-background: #fff;
  --radial-menu-color: #000;
  --radial-menu-border: #AACBD2;
  --radial-menu-active-color: #000;
  --radial-menu-active-background: #D8E6EA;
}
```

Then use the `contextMenu` callback:

```tsx
import { GraphCanvas, RadialMenu } from 'reagraph';

<GraphCanvas
  contextMenu={({ data, additional, onClose }) => (
    <RadialMenu
      onClose={onClose}
      items={[
        { label: 'Add Node', onClick: () => { alert('Add'); onClose(); } },
        { label: 'Remove Node', onClick: () => { alert('Remove'); onClose(); } }
      ]}
    />
  )}
/>
```

### Custom Context Menu

```tsx
<GraphCanvas
  contextMenu={({ data, additional, onClose }) => (
    <div style={{ background: 'white', width: 150, border: 'solid 1px blue', borderRadius: 2, padding: 5, textAlign: 'center' }}>
      <h1>{data.label}</h1>
      <button onClick={onClose}>Close Menu</button>
    </div>
  )}
/>
```

---

## Aggregate Edges

Combine multiple edges between the same nodes for cleaner visuals:

```tsx
<GraphCanvas nodes={nodes} edges={edges} aggregateEdges={true} />
```

**Behavior when enabled:**
- Multiple edges between same source/target are combined into one visual edge
- Label shows count (e.g., "3 edges")
- Edge size increases proportionally
- Directionality preserved (A→B and B→A stay separate)
- Access original edges via `data.originalEdges` on the aggregated edge

---

## Custom Nodes

Override node rendering with `renderNode`:

```tsx
<GraphCanvas
  renderNode={({ size, color, opacity, node, active, animated, id }) => (
    <group>
      <mesh>
        <torusKnotGeometry attach="geometry" args={[size, 1.25, 50, 8]} />
        <meshBasicMaterial attach="material" color={color} opacity={opacity} transparent />
      </mesh>
    </group>
  )}
/>
```

### NodeRendererProps

```typescript
interface NodeRendererProps {
  color: ColorRepresentation;
  node: InternalGraphNode;
  size: number;
  active: boolean;
  opacity: number;
  animated: boolean;
  id: string;
  selected: boolean;
}
```

Built-in node types: `Sphere`, `SphereWithIcon`, `SphereWithSvg`, `Icon`

---

## Custom Scenes

Add custom Three.js elements as children of `GraphCanvas`:

```tsx
<GraphCanvas nodes={nodes} edges={edges} layoutType="forceDirected3d">
  <directionalLight position={[0, 5, -4]} intensity={1} />
</GraphCanvas>
```

---

## Custom Layout

```tsx
<GraphCanvas
  layoutType="custom"
  layoutOverrides={{
    getNodePosition: (id: string, { nodes, drags }: NodePositionArgs) => {
      const dragPosition = drags?.[id]?.position;
      if (dragPosition) return dragPosition;

      const idx = nodes.findIndex(n => n.id === id);
      return { x: 25 * idx, y: idx % 2 === 0 ? 0 : 50, z: 1 };
    }
  } as CustomLayoutInputs}
/>
```

---

## Export as Image

```tsx
const ref = useRef<GraphCanvasRef | null>(null);

<button onClick={() => {
  const data = ref.current.exportCanvas();
  const link = document.createElement('a');
  link.setAttribute('href', data);
  link.setAttribute('download', 'graph.png');
  link.click();
}}>
  Export Graph
</button>

<GraphCanvas ref={ref} nodes={nodes} edges={edges} />
```

**Note:** You may need `glOptions={{ preserveDrawingBuffer: true }}` for export to work.

---

## Hotkeys

Recommended: use [reakeys](https://github.com/reaviz/reakeys) for binding hotkeys.

```tsx
import { useHotkeys } from 'reakeys';

const graphRef = useRef<GraphCanvasRef | null>(null);

useHotkeys([
  {
    name: 'Zoom In',
    keys: 'mod+shift+i',
    category: 'Graph',
    callback: (e) => { e?.preventDefault(); graphRef.current?.zoomIn(); }
  },
  {
    name: 'Zoom Out',
    keys: 'mod+shift+o',
    category: 'Graph',
    callback: (e) => { e?.preventDefault(); graphRef.current?.zoomOut(); }
  },
  {
    name: 'Center',
    keys: 'mod+shift+c',
    category: 'Graph',
    callback: (e) => { e?.preventDefault(); graphRef.current?.centerGraph(); }
  }
]);
```

---

## API Reference — GraphCanvas Props

| Prop | Type | Default | Description |
|---|---|---|---|
| `nodes` | `GraphNode[]` | **required** | Nodes to render |
| `edges` | `GraphEdge[]` | **required** | Edges to render |
| `layoutType` | `LayoutTypes` | `forceDirected2d` | Layout algorithm |
| `layoutOverrides` | `LayoutOverrides` | — | Layout-specific overrides |
| `theme` | `Theme` | light theme | Visual theme |
| `animated` | `boolean` | `true` | Animate graph positions |
| `disabled` | `boolean` | — | Disable interactions |
| `draggable` | `boolean` | — | Allow node dragging |
| `cameraMode` | `CameraMode` | `pan` | Camera interaction mode |
| `labelType` | `LabelVisibilityType` | `auto` | Label visibility: `auto`, `all`, `nodes`, `edges`, `none` |
| `labelFontUrl` | `string` | Roboto CDN | Custom font URL (.ttf, .otf, .woff — NOT .woff2) |
| `sizingType` | `SizingType` | `default` | Node sizing strategy |
| `sizingAttribute` | `string` | — | Attribute for `attribute` sizing |
| `defaultNodeSize` | `number` | `7` | Default node size |
| `minNodeSize` | `number` | `5` | Min node size (with sizing attributes) |
| `maxNodeSize` | `number` | `15` | Max node size (with sizing attributes) |
| `selections` | `string[]` | — | Selected node/edge IDs |
| `actives` | `string[]` | — | Active (highlighted) IDs |
| `collapsedNodeIds` | `string[]` | — | Collapsed node IDs |
| `clusterAttribute` | `string` | — | Attribute for clustering |
| `constrainDragging` | `boolean` | `false` | Constrain dragging to cluster bounds |
| `aggregateEdges` | `boolean` | — | Aggregate multiple edges between same nodes |
| `edgeArrowPosition` | `EdgeArrowPosition` | — | Arrow placement on edges |
| `edgeInterpolation` | `EdgeInterpolation` | `linear` | Edge shape: `linear`, `curved` |
| `edgeLabelPosition` | `EdgeLabelPosition` | — | Edge label placement |
| `lassoType` | `LassoType` | `none` | Lasso selection type |
| `contextMenu` | `(event: ContextMenuEvent) => ReactNode` | — | Context menu renderer |
| `renderNode` | `NodeRenderer` | — | Custom node renderer |
| `onRenderCluster` | `ClusterRenderer` | — | Custom cluster renderer |
| `glOptions` | `Object` | `{}` | WebGL canvas options (e.g. `{ preserveDrawingBuffer: true }`) |
| `minDistance` | `number` | `1000` | Min camera distance |
| `maxDistance` | `number` | `50000` | Max camera distance |
| `ref` | `Ref<GraphCanvasRef>` | — | Ref for imperative API |

---

## API Reference — GraphCanvasRef Methods

| Method | Description |
|---|---|
| `fitNodesInView(nodeIds?: string[])` | Fit camera to show all/specified nodes |
| `centerGraph(nodeIds?: string[])` | Center camera without zoom change |
| `zoomIn()` / `zoomOut()` | Zoom controls |
| `dollyIn()` / `dollyOut()` | Camera distance controls |
| `panUp()` / `panDown()` / `panLeft()` / `panRight()` | Pan controls |
| `resetCamera()` | Reset camera to defaults |
| `exportCanvas()` | Export graph as PNG data URL |
| `getGraph()` | Get underlying Graphology graph instance |

---

## Advanced Patterns

### Dynamic Graph Updates (Real-time)

```tsx
const DynamicGraph = () => {
  const [nodes, setNodes] = useState(initialNodes);
  const [edges, setEdges] = useState(initialEdges);

  useEffect(() => {
    const ws = new WebSocket('ws://localhost:8080');
    ws.onmessage = (event) => {
      const update = JSON.parse(event.data);
      if (update.type === 'addNode') {
        setNodes(prev => [...prev, update.node]);
      } else if (update.type === 'addEdge') {
        setEdges(prev => [...prev, update.edge]);
      }
    };
    return () => ws.close();
  }, []);

  return <GraphCanvas nodes={nodes} edges={edges} animated />;
};
```

### State Management (Zustand Example)

```tsx
import { create } from 'zustand';

const useGraphStore = create((set) => ({
  nodes: [],
  edges: [],
  selections: [],
  selectNode: (id) => set({ selections: [id] }),
  addNode: (node) => set((s) => ({ nodes: [...s.nodes, node] }))
}));

const GraphViz = () => {
  const { nodes, edges, selections, selectNode } = useGraphStore();
  return (
    <GraphCanvas
      nodes={nodes}
      edges={edges}
      selections={selections}
      onNodeClick={(node) => selectNode(node.id)}
    />
  );
};
```

### Path Finding

```tsx
import { bidirectional } from 'graphology-shortest-path';

const graphRef = useRef<GraphCanvasRef>();
const graph = graphRef.current?.getGraph();
const path = bidirectional(graph, startId, endId);
graphRef.current?.setSelections(path);
```

---

## Performance Optimization

### Large Graph Strategies

1. **Disable animations** for large datasets:
```tsx
<GraphCanvas animated={false} draggable={false} />
```

2. **Use simpler layouts** — `circular2d` is faster than `forceDirected2d`

3. **Reduce visual complexity**:
```tsx
<GraphCanvas labelType="none" edgeArrowPosition={undefined} sizingType="none" />
```

4. **Progressive loading** — Load subsets of nodes/edges incrementally

5. **Batch state updates** — Avoid multiple `setState` calls:
```tsx
// Good:
setNodes(prev => [...prev, ...newNodes]);
// Bad:
newNodes.forEach(n => setNodes(prev => [...prev, n]));
```

6. **Use `useMemo`** for expensive calculations:
```tsx
const processed = useMemo(() => nodes.map(n => ({
  ...n, importance: calculateImportance(n, edges)
})), [nodes, edges]);
```

---

## Troubleshooting

### Graph not rendering
The container **must** have explicit dimensions:
```tsx
<div style={{ width: '100%', height: '600px' }}>
  <GraphCanvas nodes={nodes} edges={edges} />
</div>
```

### Layout not updating
Force re-layout by changing the component `key`:
```tsx
const [layoutKey, setLayoutKey] = useState(0);
<GraphCanvas key={layoutKey} nodes={nodes} edges={edges} />
setLayoutKey(prev => prev + 1); // Trigger re-layout
```

### Font support
Supported: `.ttf`, `.otf`, `.woff`. **NOT** `.woff2`. Default: Roboto via Google Fonts CDN.

### WebGL context lost
```tsx
<GraphCanvas
  onWebGLContextLost={() => console.error('WebGL context lost')}
  onWebGLContextRestored={() => console.log('Restored')}
/>
```

---

## Migration Guide

### From v3 to v4

| Change | v3 | v4 |
|---|---|---|
| Layout type names | `treeTd2d` | `hierarchicalTd` |
| Ref API | `ref.centerGraph()` | `ref.current?.centerGraph()` |
| Theme structure | `node: { color: '#fff' }` | `node: { fill: '#fff' }` |

### From vis.js

```tsx
// vis.js: nodes: { shape: 'dot', size: 30 }, edges: { arrows: 'to' }
// Reagraph:
<GraphCanvas
  nodes={nodes.map(n => ({ ...n, size: 30 }))}
  edges={edges}
  edgeArrowPosition="end"
/>
```

### From D3

```tsx
// D3 force simulation → Reagraph:
<GraphCanvas
  layoutType="forceDirected2d"
  layoutOverrides={{
    linkStrength: 1,
    nodeStrength: -30,
    centerInertia: 0.1
  }}
/>
```

---

## FAQ

### Resizing the GraphCanvas
Wrap in a fixed-position div:
```tsx
<div style={{ position: "fixed", width: '75%', height: '75%' }}>
  <GraphCanvas nodes={n} edges={e} />
</div>
```

### Font Support
Default: `troika-three-text` with Roboto from Google CDN. Override via `labelFontUrl`. Supported: `.ttf`, `.otf`, `.woff`. **NOT** `.woff2`.

---

## Resources

- **GitHub:** https://github.com/reaviz/reagraph
- **Docs:** https://reagraph.dev
- **NPM:** https://www.npmjs.com/package/reagraph
- **Discord:** https://discord.gg/tt8wGExq35
- **Storybook:** https://reagraph.dev/?path=/story/docs-getting-started-installing--docs
- **License:** Apache-2.0
- **Figma:** https://www.figma.com/community/file/1524029217670772128
