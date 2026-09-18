import { useCallback, useEffect, useRef, useState } from 'react';

import { fetchApi } from '../hooks/useApi';
import { tenantRequestHeaders } from '../hooks/apiUtils';
import { useTenant } from '../context/useTenant';
import { FeedbackControls } from './FeedbackControls';

interface HistoryEntry {
    id: string;
    query: string;
    results_count: number;
    timestamp: string;
}

interface HistoryResponse {
    entries: HistoryEntry[];
    total: number;
}

interface HistoryPanelProps {
    onReplay: (query: string) => void;
}

function formatTime(iso: string): string {
    const date = new Date(iso);
    if (Number.isNaN(date.getTime())) return iso;
    const now = new Date();
    const diffMs = now.getTime() - date.getTime();
    const diffMin = Math.floor(diffMs / 60000);
    const diffHr = Math.floor(diffMs / 3600000);
    const diffDay = Math.floor(diffMs / 86400000);

    if (diffMin < 1) return 'just now';
    if (diffMin < 60) return `${diffMin}m ago`;
    if (diffHr < 24) return `${diffHr}h ago`;
    if (diffDay < 7) return `${diffDay}d ago`;
    return date.toLocaleDateString();
}


export function HistoryPanel({ onReplay }: HistoryPanelProps) {
    const { tenantId } = useTenant();
    const [entries, setEntries] = useState<HistoryEntry[]>([]);
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState<string | null>(null);
    const [deletingId, setDeletingId] = useState<string | null>(null);
    const tenantGenerationRef = useRef(0);
    const currentTenantRef = useRef(tenantId);

    const isCurrentTenantRequest = useCallback((generation: number, requestTenantId: string | null | undefined) => (
        generation === tenantGenerationRef.current && requestTenantId === currentTenantRef.current
    ), []);

    useEffect(() => {
        currentTenantRef.current = tenantId;
        tenantGenerationRef.current += 1;
        setEntries([]);
        setError(null);
        setDeletingId(null);
        setLoading(false);
    }, [tenantId]);

    const loadHistory = useCallback(async () => {
        const requestTenantId = tenantId;
        const requestGeneration = tenantGenerationRef.current;
        setLoading(true);
        setError(null);
        try {
            const data = await fetchApi<HistoryResponse>('/v1/history', {
                headers: tenantRequestHeaders(requestTenantId),
            });
            if (isCurrentTenantRequest(requestGeneration, requestTenantId)) {
                setEntries(data.entries);
            }
        } catch (err) {
            if (isCurrentTenantRequest(requestGeneration, requestTenantId)) {
                const message = err instanceof Error ? err.message : 'Failed to load history';
                setError(message);
            }
        } finally {
            if (isCurrentTenantRequest(requestGeneration, requestTenantId)) {
                setLoading(false);
            }
        }
    }, [isCurrentTenantRequest, tenantId]);

    useEffect(() => {
        void Promise.resolve().then(loadHistory);
    }, [loadHistory]);

    const handleReplay = useCallback(
        (query: string) => {
            onReplay(query);
        },
        [onReplay],
    );

    const handleDeleteOne = useCallback(
        async (entryId: string) => {
            const requestTenantId = tenantId;
            const requestGeneration = tenantGenerationRef.current;
            setDeletingId(entryId);
            try {
                await fetchApi(`/v1/history/${entryId}`, {
                    method: 'DELETE',
                    headers: tenantRequestHeaders(requestTenantId),
                });
                if (isCurrentTenantRequest(requestGeneration, requestTenantId)) {
                    setEntries((prev) => prev.filter((e) => e.id !== entryId));
                }
            } catch (err) {
                if (isCurrentTenantRequest(requestGeneration, requestTenantId)) {
                    const message = err instanceof Error ? err.message : 'Failed to delete entry';
                    setError(message);
                }
            } finally {
                if (isCurrentTenantRequest(requestGeneration, requestTenantId)) {
                    setDeletingId(null);
                }
            }
        },
        [isCurrentTenantRequest, tenantId],
    );

    const handleClearAll = useCallback(async () => {
        const requestTenantId = tenantId;
        const requestGeneration = tenantGenerationRef.current;
        setLoading(true);
        try {
            await fetchApi('/v1/history', {
                method: 'DELETE',
                headers: tenantRequestHeaders(requestTenantId),
            });
            if (isCurrentTenantRequest(requestGeneration, requestTenantId)) {
                setEntries([]);
            }
        } catch (err) {
            if (isCurrentTenantRequest(requestGeneration, requestTenantId)) {
                const message = err instanceof Error ? err.message : 'Failed to clear history';
                setError(message);
            }
        } finally {
            if (isCurrentTenantRequest(requestGeneration, requestTenantId)) {
                setLoading(false);
            }
        }
    }, [isCurrentTenantRequest, tenantId]);

    return (
        <div className="animate-fadeIn">
            <div className="page-header" style={{ display: 'flex', justifyContent: 'space-between', gap: 'var(--space-4)', alignItems: 'flex-start' }}>
                <div>
                    <h2>Query History</h2>
                    <p>Review and replay past queries</p>
                </div>
                <div style={{ display: 'flex', gap: 'var(--space-2)' }}>
                    <button type="button" className="btn btn-secondary" onClick={loadHistory} disabled={loading}>
                        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                            <title>Refresh</title>
                            <polyline points="23 4 23 10 17 10" />
                            <path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10" />
                        </svg>
                        Refresh
                    </button>
                    {entries.length > 0 && (
                        <button type="button" className="btn btn-secondary" onClick={handleClearAll} disabled={loading}>
                            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                                <title>Clear all</title>
                                <polyline points="3 6 5 6 21 6" />
                                <path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2" />
                            </svg>
                            Clear All
                        </button>
                    )}
                </div>
            </div>

            {error && (
                <div className="config-alert config-alert-error">
                    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                        <title>Error</title>
                        <circle cx="12" cy="12" r="10" />
                        <line x1="15" y1="9" x2="9" y2="15" />
                        <line x1="9" y1="9" x2="15" y2="15" />
                    </svg>
                    {error}
                </div>
            )}

            {loading && entries.length === 0 ? (
                <div className="config-loading">
                    <div className="spinner" />
                    <span>Loading history...</span>
                </div>
            ) : entries.length === 0 ? (
                <div className="card" style={{ textAlign: 'center', padding: 'var(--space-12)' }}>
                    <svg
                        width="64"
                        height="64"
                        viewBox="0 0 24 24"
                        fill="none"
                        stroke="currentColor"
                        strokeWidth="1.5"
                        style={{ margin: '0 auto var(--space-4)', opacity: 0.5, color: 'var(--color-text-tertiary)' }}
                    >
                        <title>No history</title>
                        <circle cx="12" cy="12" r="10" />
                        <path d="M8 14s1.5 2 4 2 4-2 4-2" />
                        <line x1="9" y1="9" x2="9.01" y2="9" />
                        <line x1="15" y1="9" x2="15.01" y2="9" />
                    </svg>
                    <p style={{ marginBottom: 'var(--space-2)' }}>No query history yet</p>
                    <span style={{ fontSize: 'var(--text-xs)', color: 'var(--color-text-tertiary)' }}>
                        Queries you run in the Query Interface will appear here.
                    </span>
                </div>
            ) : (
                <div className="card" style={{ overflow: 'hidden', padding: 0 }}>
                    <div style={{ overflowX: 'auto' }}>
                        <table className="table" style={{ marginBottom: 0 }}>
                            <thead>
                                <tr>
                                    <th style={{ width: '50%' }}>Query</th>
                                    <th style={{ width: '10%' }}>Results</th>
                                    <th style={{ width: '20%' }}>Time</th>
                                    <th style={{ width: '20%' }}>Actions</th>
                                </tr>
                            </thead>
                            <tbody>
                                {entries.map((entry) => (
                                    <tr key={entry.id}>
                                        <td>
                                            <span
                                                style={{
                                                    display: 'block',
                                                    maxWidth: '400px',
                                                    overflow: 'hidden',
                                                    textOverflow: 'ellipsis',
                                                    whiteSpace: 'nowrap',
                                                    color: 'var(--color-text-primary)',
                                                    fontWeight: 500,
                                                }}
                                                title={entry.query}
                                            >
                                                {entry.query}
                                            </span>
                                        </td>
                                        <td>
                                            <span className="badge badge-info">{entry.results_count}</span>
                                        </td>
                                        <td style={{ fontSize: 'var(--text-sm)', color: 'var(--color-text-tertiary)' }}>
                                            {formatTime(entry.timestamp)}
                                        </td>
                                        <td>
                                            <div style={{ display: 'flex', gap: 'var(--space-2)' }}>
                                                <button
                                                    type="button"
                                                    className="btn btn-secondary"
                                                    style={{ padding: 'var(--space-1) var(--space-3)', fontSize: 'var(--text-xs)' }}
                                                    onClick={() => handleReplay(entry.query)}
                                                    title="Replay this query"
                                                >
                                                    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                                                        <title>Replay</title>
                                                        <polygon points="5 3 19 12 5 21 5 3" />
                                                    </svg>
                                                    Replay
                                                </button>
                                                <button
                                                    type="button"
                                                    className="btn btn-secondary"
                                                    style={{ padding: 'var(--space-1) var(--space-2)', fontSize: 'var(--text-xs)', minWidth: '32px' }}
                                                    onClick={() => handleDeleteOne(entry.id)}
                                                    disabled={deletingId === entry.id}
                                                    title="Delete this entry"
                                                >
                                                    {deletingId === entry.id ? (
                                                        <span className="spinner" style={{ width: 14, height: 14 }} />
                                                    ) : (
                                                        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                                                            <title>Delete</title>
                                                            <line x1="18" y1="6" x2="6" y2="18" />
                                                            <line x1="6" y1="6" x2="18" y2="18" />
                                                        </svg>
                                                    )}
                                                </button>
                                                <FeedbackControls
                                                    targetKind="history"
                                                    targetId={entry.id}
                                                    label="History feedback"
                                                    compact
                                                />
                                            </div>
                                        </td>
                                    </tr>
                                ))}
                            </tbody>
                        </table>
                    </div>
                    {entries.length > 0 && (
                        <div style={{
                            padding: 'var(--space-3) var(--space-6)',
                            borderTop: '1px solid var(--color-border)',
                            display: 'flex',
                            justifyContent: 'space-between',
                            alignItems: 'center',
                            fontSize: 'var(--text-sm)',
                            color: 'var(--color-text-tertiary)',
                        }}>
                            <span>{entries.length} {entries.length === 1 ? 'entry' : 'entries'}</span>
                            <button
                                type="button"
                                className="btn btn-secondary"
                                style={{ padding: 'var(--space-1) var(--space-3)', fontSize: 'var(--text-xs)' }}
                                onClick={handleClearAll}
                                disabled={loading}
                            >
                                Clear All History
                            </button>
                        </div>
                    )}
                </div>
            )}
        </div>
    );
}
