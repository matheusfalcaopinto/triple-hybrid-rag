import { useCallback, useRef, useState } from 'react';
import ReactFlow, {
    addEdge,
    Background,
    type Connection,
    Controls,
    type Edge,
    Handle,
    type Node,
    type NodeProps,
    Position,
    useEdgesState,
    useNodesState,
} from 'reactflow';
import 'reactflow/dist/style.css';

import { fetchApi } from '../hooks/useApi';
import { tenantRequestHeaders } from '../hooks/apiUtils';
import { useTenant } from '../context/useTenant';

/* ────────────────────────────────────────────────────────────────────────
   Node Type Configuration
   ──────────────────────────────────────────────────────────────────────── */

const NODE_COLORS: Record<string, string> = {
    ingest: 'var(--color-accent-primary)',
    chunk: 'var(--color-accent-secondary)',
    embed: 'var(--color-success)',
    search: 'var(--color-info)',
    rerank: 'var(--color-warning)',
    export: 'var(--color-error)',
};

const NODE_ICONS: Record<string, string> = {
    ingest: '⬇',
    chunk: '✂',
    embed: '◆',
    search: '◉',
    rerank: '⇅',
    export: '⬆',
};

interface PipelineNodeData {
    label: string;
    nodeType: string;
}

interface PipelineExportArtifact {
    version: string;
    nodes: Array<{
        id: string;
        type: string;
        label: string;
        position: { x: number; y: number };
    }>;
    edges: Array<{ id: string; source: string; target: string }>;
    created_at: string;
    source: 'dashboard-pipeline-editor';
    artifact_id: string;
    status: string;
    warnings: string[];
}

interface PipelineExportState {
    loading: boolean;
    artifact: PipelineExportArtifact | null;
    error: string | null;
}

const NODE_TYPES = [
    { type: 'ingest', label: 'Ingest' },
    { type: 'chunk', label: 'Chunk' },
    { type: 'embed', label: 'Embed' },
    { type: 'search', label: 'Search' },
    { type: 'rerank', label: 'Rerank' },
    { type: 'export', label: 'Export' },
] as const;

/* ────────────────────────────────────────────────────────────────────────
   Custom Pipeline Node Component
   ──────────────────────────────────────────────────────────────────────── */

function PipelineNode({ data }: NodeProps<PipelineNodeData>) {
    const accentColor = NODE_COLORS[data.nodeType] ?? 'var(--color-accent-primary)';
    const icon = NODE_ICONS[data.nodeType] ?? '●';

    return (
        <div
            className="pipeline-flow-node"
            style={{
                background: 'var(--color-bg-glass)',
                backdropFilter: 'blur(12px)',
                border: `2px solid ${accentColor}`,
                borderRadius: 'var(--radius-lg)',
                padding: 'var(--space-3) var(--space-5)',
                minWidth: '140px',
                textAlign: 'center',
                boxShadow: `0 0 12px ${accentColor}33`,
                transition: 'box-shadow var(--transition-fast)',
            }}
        >
            <Handle
                type="target"
                position={Position.Top}
                style={{
                    background: accentColor,
                    border: '2px solid var(--color-bg-primary)',
                    width: '12px',
                    height: '12px',
                }}
            />
            <div
                style={{
                    fontSize: 'var(--text-2xl)',
                    lineHeight: 1,
                    marginBottom: 'var(--space-1)',
                }}
            >
                {icon}
            </div>
            <div
                style={{
                    fontSize: 'var(--text-sm)',
                    fontWeight: 600,
                    color: 'var(--color-text-primary)',
                }}
            >
                {data.label}
            </div>
            <div
                style={{
                    fontSize: 'var(--text-xs)',
                    color: accentColor,
                    textTransform: 'uppercase',
                    letterSpacing: '0.05em',
                    marginTop: 'var(--space-1)',
                }}
            >
                {data.nodeType}
            </div>
            <Handle
                type="source"
                position={Position.Bottom}
                style={{
                    background: accentColor,
                    border: '2px solid var(--color-bg-primary)',
                    width: '12px',
                    height: '12px',
                }}
            />
        </div>
    );
}

/* ────────────────────────────────────────────────────────────────────────
   Initial Layout
   ──────────────────────────────────────────────────────────────────────── */

const INITIAL_NODES: Node<PipelineNodeData>[] = [
    {
        id: '1',
        type: 'pipelineNode',
        position: { x: 100, y: 50 },
        data: { label: 'Ingest', nodeType: 'ingest' },
    },
    {
        id: '2',
        type: 'pipelineNode',
        position: { x: 100, y: 180 },
        data: { label: 'Chunk', nodeType: 'chunk' },
    },
    {
        id: '3',
        type: 'pipelineNode',
        position: { x: 100, y: 310 },
        data: { label: 'Embed', nodeType: 'embed' },
    },
    {
        id: '4',
        type: 'pipelineNode',
        position: { x: 320, y: 50 },
        data: { label: 'Search', nodeType: 'search' },
    },
    {
        id: '5',
        type: 'pipelineNode',
        position: { x: 320, y: 180 },
        data: { label: 'Rerank', nodeType: 'rerank' },
    },
    {
        id: '6',
        type: 'pipelineNode',
        position: { x: 320, y: 310 },
        data: { label: 'Export', nodeType: 'export' },
    },
];

const INITIAL_EDGES: Edge[] = [
    { id: 'e1-2', source: '1', target: '2', animated: true },
    { id: 'e2-3', source: '2', target: '3', animated: true },
    { id: 'e3-4', source: '3', target: '4', animated: true },
    { id: 'e4-5', source: '4', target: '5', animated: true },
    { id: 'e5-6', source: '5', target: '6', animated: true },
];

/* ────────────────────────────────────────────────────────────────────────
   Main Component
   ──────────────────────────────────────────────────────────────────────── */

const NODE_TYPES_REGISTRY = { pipelineNode: PipelineNode };

let nodeIdCounter = 10;

export function PipelineFlowEditor() {
    const { tenantId } = useTenant();
    const [nodes, setNodes, onNodesChange] = useNodesState(INITIAL_NODES);
    const [edges, setEdges, onEdgesChange] = useEdgesState(INITIAL_EDGES);
    const [exportState, setExportState] = useState<PipelineExportState>({
        loading: false,
        artifact: null,
        error: null,
    });
    const reactFlowWrapper = useRef<HTMLDivElement>(null);

    const onConnect = useCallback(
        (connection: Connection) => {
            setEdges((eds) => addEdge({ ...connection, animated: true }, eds));
        },
        [setEdges],
    );

    const onDragOver = useCallback((event: React.DragEvent<HTMLDivElement>) => {
        event.preventDefault();
        event.dataTransfer.dropEffect = 'move';
    }, []);

    const onDrop = useCallback(
        (event: React.DragEvent<HTMLDivElement>) => {
            event.preventDefault();
            const nodeType = event.dataTransfer.getData('application/reactflow-node-type');
            if (!nodeType || !reactFlowWrapper.current) return;

            const bounds = reactFlowWrapper.current.getBoundingClientRect();
            const position = {
                x: event.clientX - bounds.left - 70,
                y: event.clientY - bounds.top - 40,
            };

            const newId = String(nodeIdCounter++);
            const label = nodeType.charAt(0).toUpperCase() + nodeType.slice(1);
            const newNode: Node<PipelineNodeData> = {
                id: newId,
                type: 'pipelineNode',
                position,
                data: { label, nodeType },
            };

            setNodes((nds) => [...nds, newNode]);
        },
        [setNodes],
    );

    const handleExport = useCallback(async () => {
        setExportState({ loading: true, artifact: null, error: null });
        try {
            const artifact = await fetchApi<PipelineExportArtifact>('/v1/pipelines/export', {
                method: 'POST',
                headers: tenantRequestHeaders(tenantId),
                body: JSON.stringify({
                    nodes: nodes.map((n) => ({
                        id: n.id,
                        type: n.data.nodeType,
                        label: n.data.label,
                        position: n.position,
                    })),
                    edges: edges.map((e) => ({
                        id: e.id,
                        source: e.source,
                        target: e.target,
                    })),
                }),
            });
            setExportState({ loading: false, artifact, error: null });
        } catch (err) {
            const message = err instanceof Error ? err.message : 'Pipeline export failed';
            setExportState({ loading: false, artifact: null, error: message });
        }
    }, [nodes, edges, tenantId]);

    const handleClear = useCallback(() => {
        setNodes([]);
        setEdges([]);
        setExportState({ loading: false, artifact: null, error: null });
    }, [setNodes, setEdges]);

    const handleReset = useCallback(() => {
        setNodes(INITIAL_NODES);
        setEdges(INITIAL_EDGES);
        setExportState({ loading: false, artifact: null, error: null });
    }, [setNodes, setEdges]);

    const nodeCount = nodes.length;
    const edgeCount = edges.length;

    return (
        <div className="animate-fadeIn" style={{ height: '100%', display: 'flex', flexDirection: 'column' }}>
            <div className="page-header">
                <h2>Pipeline Flow Editor</h2>
                <p>Drag and drop pipeline steps to build your RAG configuration</p>
            </div>

            {/* Toolbar */}
            <div className="card" style={{ marginBottom: 'var(--space-4)' }}>
                <div
                    style={{
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'space-between',
                        flexWrap: 'wrap',
                        gap: 'var(--space-3)',
                    }}
                >
                    <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-3)', flexWrap: 'wrap' }}>
                        <span
                            style={{
                                fontSize: 'var(--text-sm)',
                                color: 'var(--color-text-secondary)',
                                fontWeight: 500,
                            }}
                        >
                            Drag to add:
                        </span>
                        {NODE_TYPES.map((nt) => (
                            <button
                                key={nt.type}
                                type="button"
                                draggable
                                onDragStart={(event) => {
                                    event.dataTransfer.setData('application/reactflow-node-type', nt.type);
                                    event.dataTransfer.effectAllowed = 'move';
                                }}
                                onClick={() => {
                                    const newId = String(nodeIdCounter++);
                                    const label = nt.type.charAt(0).toUpperCase() + nt.type.slice(1);
                                    const newNode: Node<PipelineNodeData> = {
                                        id: newId,
                                        type: 'pipelineNode',
                                        position: {
                                            x: 100 + nodes.length * 20,
                                            y: 100 + nodes.length * 20,
                                        },
                                        data: { label, nodeType: nt.type },
                                    };
                                    setNodes((nds) => [...nds, newNode]);
                                }}
                                style={{
                                    display: 'inline-flex',
                                    alignItems: 'center',
                                    gap: 'var(--space-2)',
                                    padding: 'var(--space-2) var(--space-3)',
                                    borderRadius: 'var(--radius-md)',
                                    border: `2px solid ${NODE_COLORS[nt.type]}`,
                                    background: `${NODE_COLORS[nt.type]}1a`,
                                    cursor: 'grab',
                                    fontSize: 'var(--text-sm)',
                                    fontWeight: 500,
                                    color: 'var(--color-text-primary)',
                                    transition: 'all var(--transition-fast)',
                                    userSelect: 'none',
                                }}
                                title={`Drag to add ${nt.label} node or click to add`}
                            >
                                <span style={{ fontSize: 'var(--text-base)' }}>
                                    {NODE_ICONS[nt.type]}
                                </span>
                                {nt.label}
                            </button>
                        ))}
                    </div>
                    <div style={{ display: 'flex', gap: 'var(--space-2)', alignItems: 'center' }}>
                        <span
                            style={{
                                fontSize: 'var(--text-xs)',
                                color: 'var(--color-text-tertiary)',
                                fontFamily: 'var(--font-mono)',
                            }}
                        >
                            {nodeCount} nodes · {edgeCount} edges
                        </span>
                    </div>
                </div>
            </div>

            {/* Flow Canvas */}
            <div
                ref={reactFlowWrapper}
                className="card"
                style={{
                    flex: 1,
                    minHeight: '500px',
                    padding: 0,
                    overflow: 'hidden',
                    position: 'relative',
                }}
            >
                <ReactFlow
                    nodes={nodes}
                    edges={edges}
                    onNodesChange={onNodesChange}
                    onEdgesChange={onEdgesChange}
                    onConnect={onConnect}
                    onDragOver={onDragOver}
                    onDrop={onDrop}
                    nodeTypes={NODE_TYPES_REGISTRY}
                    fitView
                    fitViewOptions={{ padding: 0.2 }}
                    defaultEdgeOptions={{
                        style: { stroke: 'var(--color-text-muted)', strokeWidth: 2 },
                    }}
                    style={{ background: 'var(--color-bg-primary)' }}
                >
                    <Background color="var(--color-text-muted)" gap={20} size={1} />
                    <Controls
                        style={{
                            background: 'var(--color-bg-glass)',
                            backdropFilter: 'blur(12px)',
                            border: '1px solid var(--color-border)',
                            borderRadius: 'var(--radius-lg)',
                            overflow: 'hidden',
                        }}
                    />
                </ReactFlow>
            </div>

            {/* Actions */}
            <div
                style={{
                    marginTop: 'var(--space-4)',
                    display: 'flex',
                    gap: 'var(--space-3)',
                    alignItems: 'center',
                }}
            >
                <button type="button" className="btn btn-primary" onClick={handleExport} disabled={exportState.loading}>
                    {exportState.loading ? 'Exporting...' : 'Export Pipeline JSON'}
                </button>
                <button type="button" className="btn btn-secondary" onClick={handleReset}>
                    Reset Default
                </button>
                <button type="button" className="btn btn-secondary" onClick={handleClear}>
                    Clear All
                </button>
                {exportState.artifact && (
                    <span
                        className="badge badge-success"
                        style={{
                            fontSize: 'var(--text-sm)',
                            padding: 'var(--space-2) var(--space-4)',
                        }}
                    >
                        Exported artifact {exportState.artifact.artifact_id}
                    </span>
                )}
            </div>
            {exportState.error && (
                <div className="config-alert config-alert-error" style={{ marginTop: 'var(--space-4)' }}>
                    Export failed: {exportState.error}
                </div>
            )}
            {exportState.artifact && (
                <div className="card" style={{ marginTop: 'var(--space-4)' }} aria-live="polite">
                    <div className="card-header">
                        <div>
                            <h3>Pipeline Export Artifact</h3>
                            <p style={{ fontSize: 'var(--text-sm)' }}>
                                Backend-generated JSON from {exportState.artifact.source}
                            </p>
                        </div>
                        <span className="badge badge-info">{exportState.artifact.version}</span>
                    </div>
                    <pre
                        style={{
                            marginTop: 'var(--space-4)',
                            padding: 'var(--space-4)',
                            borderRadius: 'var(--radius-lg)',
                            background: 'var(--color-bg-tertiary)',
                            color: 'var(--color-text-secondary)',
                            overflowX: 'auto',
                            fontSize: 'var(--text-xs)',
                        }}
                    >
                        {JSON.stringify(exportState.artifact, null, 2)}
                    </pre>
                </div>
            )}
        </div>
    );
}
