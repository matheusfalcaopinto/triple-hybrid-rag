import { useCallback, useEffect, useMemo, useState } from 'react';
import { useConfig, useMemory } from '../hooks/useApi';
import { useTenant } from '../context/useTenant';
import type { ConfigItem, MemoryApiResponse, MemoryRecord } from '../hooks/useApi';

const SCOPE_OPTIONS = ['user', 'session', 'agent', 'retrieval_trace', 'compression'] as const;

function formatJson(value: unknown): string {
    if (!value || (typeof value === 'object' && Object.keys(value as Record<string, unknown>).length === 0)) {
        return '{}';
    }
    try {
        return JSON.stringify(value, null, 2);
    } catch {
        return '{}';
    }
}

function parseJsonObject(value: string, label: string): Record<string, unknown> {
    const trimmed = value.trim();
    if (!trimmed) return {};
    const parsed = JSON.parse(trimmed);
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
        throw new Error(`${label} must be a JSON object`);
    }
    return parsed as Record<string, unknown>;
}

function configValue(config: Record<string, ConfigItem>, key: string): unknown {
    return config[key]?.value;
}

function formatTimestamp(value?: string | null): string {
    if (!value) return 'Not recorded';
    const parsed = new Date(value);
    return Number.isNaN(parsed.getTime()) ? value : parsed.toLocaleString();
}

function memoryTitle(memory: MemoryRecord): string {
    return memory.fact_key || memory.memory_id;
}

function providerLabel(response: MemoryApiResponse | null, config: Record<string, ConfigItem>): string {
    const provider = response?.provider || configValue(config, 'rag_memory_store_provider');
    return typeof provider === 'string' && provider.trim() ? provider : 'Not reported';
}

export function MemoryPage() {
    const { tenantId, subjectId } = useTenant();
    return <MemoryPageScoped key={JSON.stringify([tenantId, subjectId])} />;
}

function MemoryPageScoped() {
    const { loading, error, exportMemories, searchMemories, createMemory, deleteMemory } = useMemory();
    const { getConfig } = useConfig();
    const [config, setConfig] = useState<Record<string, ConfigItem>>({});
    const [response, setResponse] = useState<MemoryApiResponse | null>(null);
    const [memories, setMemories] = useState<MemoryRecord[]>([]);
    const [message, setMessage] = useState<{ type: 'success' | 'error'; text: string } | null>(null);
    const [query, setQuery] = useState('');
    const [text, setText] = useState('');
    const [memoryId, setMemoryId] = useState('');
    const [scope, setScope] = useState<(typeof SCOPE_OPTIONS)[number]>('user');
    const [confidence, setConfidence] = useState('1');
    const [metadataJson, setMetadataJson] = useState('{}');
    const [compressionJson, setCompressionJson] = useState('{}');

    const compressionEnabled = useMemo(() => {
        if (response) return response.compression_enabled;
        return configValue(config, 'rag_memory_compression_enabled') === true;
    }, [config, response]);

    const loadMemory = useCallback(async () => {
        const [configResponse, memoryResponse] = await Promise.all([getConfig(), exportMemories(false)]);
        if (configResponse?.config) setConfig(configResponse.config);
        if (memoryResponse) {
            setResponse(memoryResponse);
            setMemories(memoryResponse.memories || []);
        }
    }, [exportMemories, getConfig]);

    useEffect(() => {
        void Promise.resolve().then(loadMemory);
    }, [loadMemory]);

    const handleSearch = async () => {
        const result = await searchMemories({ query, top_k: 20 });
        if (!result) return;
        setResponse(result);
        setMemories(result.memories || []);
        setMessage({ type: 'success', text: `Loaded ${result.memories?.length ?? 0} memory record(s)` });
    };

    const handleCreate = async () => {
        if (!text.trim()) {
            setMessage({ type: 'error', text: 'Memory text is required' });
            return;
        }
        try {
            const metadata = parseJsonObject(metadataJson, 'Metadata');
            const compression = parseJsonObject(compressionJson, 'Compression');
            const result = await createMemory({
                ...(memoryId.trim() ? { memory_id: memoryId.trim() } : {}),
                text: text.trim(),
                scope,
                confidence: Number(confidence),
                metadata,
                compression,
            });
            if (!result?.memory) return;
            setResponse(result);
            setMemories((previous) => [result.memory as MemoryRecord, ...previous.filter((item) => item.memory_id !== result.memory?.memory_id)]);
            setText('');
            setMemoryId('');
            setMetadataJson('{}');
            setCompressionJson('{}');
            setMessage({ type: 'success', text: `Stored memory ${result.memory.memory_id}` });
        } catch (err) {
            setMessage({ type: 'error', text: err instanceof Error ? err.message : 'Memory could not be stored' });
        }
    };

    const handleDelete = async (id: string) => {
        const result = await deleteMemory(id);
        if (!result) return;
        setResponse(result);
        setMemories((previous) => previous.filter((item) => item.memory_id !== id));
        setMessage({ type: 'success', text: `Deleted memory ${id}` });
    };

    return (
        <div className="animate-fadeIn">
            <div className="page-header" style={{ display: 'flex', justifyContent: 'space-between', gap: 'var(--space-4)', alignItems: 'flex-start' }}>
                <div>
                    <h2>Memory</h2>
                    <p>Tenant-scoped memory records with provider, compression, and history metadata.</p>
                </div>
                <button type="button" className="btn btn-secondary" onClick={loadMemory} disabled={loading}>Refresh</button>
            </div>

            {(error || message) && (
                <div className={`config-alert ${error || message?.type === 'error' ? 'config-alert-error' : 'config-alert-success'}`}>
                    {error || message?.text}
                </div>
            )}

            <div className="card" style={{ marginBottom: 'var(--space-6)' }}>
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 'var(--space-4)' }}>
                    <div>
                        <span className="form-label">Memory Provider</span>
                        <span className="form-input" aria-label="Memory provider">{providerLabel(response, config)}</span>
                    </div>
                    <div>
                        <span className="form-label">Compression</span>
                        <span className={`badge ${compressionEnabled ? 'badge-success' : 'badge-warning'}`}>{compressionEnabled ? 'Enabled' : 'Disabled'}</span>
                    </div>
                    <div>
                        <span className="form-label">Tenant / Subject</span>
                        <span className="form-input" aria-label="Memory tenant subject">{response ? `${response.tenant_id} / ${response.subject_id}` : 'Not loaded'}</span>
                    </div>
                </div>
            </div>

            <div style={{ display: 'grid', gridTemplateColumns: 'minmax(280px, 380px) 1fr', gap: 'var(--space-6)' }}>
                <section className="card">
                    <div className="card-header">
                        <div>
                            <h3>Store Memory</h3>
                            <p style={{ fontSize: 'var(--text-sm)' }}>Uses /v1/memory with server-resolved tenant and subject.</p>
                        </div>
                    </div>
                    <div className="form-group">
                        <label className="form-label" htmlFor="memory-id">Public Memory ID</label>
                        <input id="memory-id" className="form-input" placeholder="Optional stable id" value={memoryId} onChange={(event) => setMemoryId(event.target.value)} />
                    </div>
                    <div className="form-group">
                        <label className="form-label" htmlFor="memory-text">Memory Text</label>
                        <textarea id="memory-text" className="form-input" rows={4} value={text} onChange={(event) => setText(event.target.value)} />
                    </div>
                    <div className="form-group">
                        <label className="form-label" htmlFor="memory-scope">Scope</label>
                        <select id="memory-scope" className="form-input" value={scope} onChange={(event) => setScope(event.target.value as (typeof SCOPE_OPTIONS)[number])}>
                            {SCOPE_OPTIONS.map((option) => <option key={option} value={option}>{option}</option>)}
                        </select>
                    </div>
                    <div className="form-group">
                        <label className="form-label" htmlFor="memory-confidence">Confidence</label>
                        <input id="memory-confidence" className="form-input" type="number" min="0" max="1" step="0.01" value={confidence} onChange={(event) => setConfidence(event.target.value)} />
                    </div>
                    <div className="form-group">
                        <label className="form-label" htmlFor="memory-metadata">Metadata JSON</label>
                        <textarea id="memory-metadata" className="form-input" rows={3} value={metadataJson} onChange={(event) => setMetadataJson(event.target.value)} />
                    </div>
                    <div className="form-group">
                        <label className="form-label" htmlFor="memory-compression">Compression JSON</label>
                        <textarea id="memory-compression" className="form-input" rows={3} value={compressionJson} onChange={(event) => setCompressionJson(event.target.value)} />
                    </div>
                    <button type="button" className="btn btn-primary" onClick={handleCreate} disabled={loading}>Store Memory</button>
                </section>

                <section className="card">
                    <div className="card-header">
                        <div>
                            <h3>Memory History</h3>
                            <p style={{ fontSize: 'var(--text-sm)' }}>Search and export current tenant memory records.</p>
                        </div>
                    </div>
                    <div style={{ display: 'flex', gap: 'var(--space-3)', marginBottom: 'var(--space-4)' }}>
                        <input className="form-input" aria-label="Search memory" placeholder="Search memory text" value={query} onChange={(event) => setQuery(event.target.value)} />
                        <button type="button" className="btn btn-secondary" onClick={handleSearch} disabled={loading}>Search</button>
                    </div>
                    {loading && memories.length === 0 ? (
                        <div className="config-loading"><div className="spinner" /><span>Loading memory...</span></div>
                    ) : memories.length === 0 ? (
                        <div className="empty-state">No memory records found.</div>
                    ) : (
                        <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-3)' }}>
                            {memories.map((memory) => (
                                <article key={memory.memory_id} className="config-item-card">
                                    <div className="config-item-header">
                                        <span className="config-item-label">{memoryTitle(memory)}</span>
                                        <span className="badge badge-info">{memory.scope}</span>
                                    </div>
                                    <p style={{ whiteSpace: 'pre-wrap', marginBottom: 'var(--space-3)' }}>{memory.text}</p>
                                    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(160px, 1fr))', gap: 'var(--space-2)', fontSize: 'var(--text-xs)', color: 'var(--color-text-tertiary)' }}>
                                        <span>ID: {memory.memory_id}</span>
                                        <span>Status: {memory.status}</span>
                                        <span>Confidence: {memory.confidence}</span>
                                        <span>Created: {formatTimestamp(memory.created_at)}</span>
                                        <span>Agent: {memory.agent_id || 'none'}</span>
                                        <span>Session: {memory.session_id || 'none'}</span>
                                    </div>
                                    <details style={{ marginTop: 'var(--space-3)' }}>
                                        <summary>Metadata and compression</summary>
                                        <pre style={{ whiteSpace: 'pre-wrap', fontSize: 'var(--text-xs)' }}>{formatJson({ metadata: memory.metadata, compression: memory.compression })}</pre>
                                    </details>
                                    <button type="button" className="btn btn-secondary" style={{ marginTop: 'var(--space-3)' }} onClick={() => handleDelete(memory.memory_id)} disabled={loading}>Delete</button>
                                </article>
                            ))}
                        </div>
                    )}
                </section>
            </div>
        </div>
    );
}
