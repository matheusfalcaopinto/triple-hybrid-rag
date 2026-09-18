import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useAuth } from '../context/AuthContext';
import { useTenant } from '../context/useTenant';
import { mergeHeaders, readJsonResponse, resolveApiUrl, tenantRequestHeaders } from '../hooks/apiUtils';

type QueueStatus = 'pending' | 'running' | 'completed' | 'failed' | string;

interface GraphWriteQueueEntry {
    operation_id?: string;
    tenant_id?: string;
    topic_id?: string;
    entity_id?: string;
    operation_type?: string;
    status?: QueueStatus;
    attempts?: number;
    error?: string | null;
    created_at?: string;
    updated_at?: string;
}

interface GraphWriteQueueRecord {
    enabled?: boolean;
    pending_count?: number;
    running_count?: number;
    completed_count?: number;
    failed_count?: number;
    total_count?: number;
    count_scope?: string;
    limit?: number | null;
    truncated?: boolean;
    active_scopes?: string[];
    entries?: GraphWriteQueueEntry[];
}

interface GraphWriteQueueResponse {
    api_version?: string;
    operation?: string;
    tenant_id?: string;
    subject_id?: string;
    status?: string;
    queue?: GraphWriteQueueRecord;
}

interface GraphWriteActionResponse {
    operation?: string;
    tenant_id?: string;
    subject_id?: string;
    status?: string;
    recovered_count?: number;
    failed_count?: number;
    operation_id?: string;
    results?: unknown[];
    result?: unknown;
}

type LoadState = 'idle' | 'loading' | 'ready' | 'error';

const WRITE_ROLES = new Set(['owner', 'admin', 'member', 'editor']);
const DEFAULT_RECOVERY_LIMIT = 10;

function numberOrZero(value: unknown): number {
    return typeof value === 'number' && Number.isFinite(value) ? value : 0;
}

function queueCountLabel(queue: GraphWriteQueueRecord | undefined): string {
    const pending = numberOrZero(queue?.pending_count);
    const running = numberOrZero(queue?.running_count);
    const completed = numberOrZero(queue?.completed_count);
    const failed = numberOrZero(queue?.failed_count);
    return `${pending} pending · ${running} running · ${completed} completed · ${failed} failed`;
}

function statusBadgeClass(status: string | undefined): string {
    if (status === 'completed' || status === 'pass' || status === 'empty') return 'badge-success';
    if (status === 'error' || status === 'failed') return 'badge-warning';
    return 'badge-info';
}

function responseErrorMessage(response: Response, payload: unknown): string {
    const detail = typeof payload === 'object' && payload !== null
        ? (payload as Record<string, unknown>).detail
        : undefined;
    if (typeof detail === 'string' && detail.trim()) {
        return detail;
    }
    if (response.status === 403) return 'Graph write queue access is not authorized for this tenant.';
    if (response.status === 503) return 'Graph write queue storage is unavailable.';
    return `Graph write queue request failed with HTTP ${response.status}`;
}

function safeEntryError(error: string | null | undefined): string | null {
    if (!error?.trim()) return null;
    return error.length > 160 ? `${error.slice(0, 157)}...` : error;
}

function parseRecoveryLimit(limitInput: string): number | null {
    const trimmed = limitInput.trim();
    if (!/^\d+$/.test(trimmed)) return null;
    const limit = Number(trimmed);
    if (!Number.isSafeInteger(limit) || limit < 1 || limit > 100) return null;
    return limit;
}

function actionFailureMessage(payload: GraphWriteActionResponse, actionLabel: string): string | null {
    const status = payload.status?.toLowerCase();
    const failedCount = numberOrZero(payload.failed_count);
    if (status !== 'error' && status !== 'failed' && failedCount === 0) return null;
    return `${actionLabel} finished with ${failedCount} failed operation${failedCount === 1 ? '' : 's'}. Refresh shows the current queue state.`;
}

export function GraphWriteQueuePanel() {
    const { tenantId } = useTenant();
    return <GraphWriteQueuePanelBody key={tenantId ?? 'unassigned'} />;
}

function GraphWriteQueuePanelBody() {
    const { tenantId, isReady } = useTenant();
    const { tenants } = useAuth();
    const [loadState, setLoadState] = useState<LoadState>('idle');
    const [queueResponse, setQueueResponse] = useState<GraphWriteQueueResponse | null>(null);
    const [error, setError] = useState<string | null>(null);
    const [actionMessage, setActionMessage] = useState<string | null>(null);
    const [limitInput, setLimitInput] = useState(String(DEFAULT_RECOVERY_LIMIT));
    const [pendingOperationId, setPendingOperationId] = useState<string | null>(null);
    const requestGenerationRef = useRef(0);
    const abortRef = useRef<AbortController | null>(null);

    const selectedTenantRole = useMemo(() => {
        return tenants.find((tenant) => tenant.id === tenantId)?.role?.toLowerCase() ?? null;
    }, [tenantId, tenants]);
    const canRequestWrites = selectedTenantRole !== null && WRITE_ROLES.has(selectedTenantRole);

    const requestQueue = useCallback(async <T,>(
        endpoint: string,
        options: RequestInit = {},
        generation: number,
        signal: AbortSignal,
    ): Promise<T | null> => {
        const { headers: requestHeaders, ...restOptions } = options;
        const response = await fetch(resolveApiUrl(endpoint), {
            ...restOptions,
            credentials: 'include',
            headers: mergeHeaders(requestHeaders, tenantRequestHeaders(tenantId)),
            signal,
        });
        const payload = await readJsonResponse<unknown>(response).catch(() => undefined);
        if (requestGenerationRef.current !== generation || signal.aborted) return null;
        if (!response.ok) {
            throw new Error(responseErrorMessage(response, payload));
        }
        return (payload ?? null) as T | null;
    }, [tenantId]);

    const refreshQueue = useCallback(async (options: { preserveActionMessage?: boolean } = {}) => {
        if (!isReady || !tenantId.trim()) {
            abortRef.current?.abort();
            requestGenerationRef.current += 1;
            setQueueResponse(null);
            setError(null);
            setActionMessage(null);
            setLoadState('idle');
            return;
        }
        const generation = requestGenerationRef.current + 1;
        requestGenerationRef.current = generation;
        abortRef.current?.abort();
        const controller = new AbortController();
        abortRef.current = controller;
        setLoadState('loading');
        if (!options.preserveActionMessage) {
            setError(null);
        }
        try {
            const payload = await requestQueue<GraphWriteQueueResponse>(
                '/v1/graph/write-queue',
                {},
                generation,
                controller.signal,
            );
            if (payload === null) return;
            setQueueResponse(payload);
            setLoadState('ready');
        } catch (err) {
            if (controller.signal.aborted || requestGenerationRef.current !== generation) return;
            setQueueResponse(null);
            setError(err instanceof Error ? err.message : 'Graph write queue request failed.');
            setLoadState('error');
        }
    }, [isReady, requestQueue, tenantId]);

    useEffect(() => {
        let active = true;
        queueMicrotask(() => {
            if (active) void refreshQueue();
        });
        return () => {
            active = false;
            abortRef.current?.abort();
            requestGenerationRef.current += 1;
        };
    }, [refreshQueue]);

    const runRecover = useCallback(async () => {
        const limit = parseRecoveryLimit(limitInput);
        if (limit === null) {
            setActionMessage('Recovery limit must be a whole number between 1 and 100.');
            return;
        }
        const generation = requestGenerationRef.current + 1;
        requestGenerationRef.current = generation;
        abortRef.current?.abort();
        const controller = new AbortController();
        abortRef.current = controller;
        setPendingOperationId('__recover__');
        setActionMessage(null);
        setError(null);
        try {
            const payload = await requestQueue<GraphWriteActionResponse>(
                '/v1/graph/write-queue/recover',
                {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ limit }),
                },
                generation,
                controller.signal,
            );
            if (payload === null) return;
            const failureMessage = actionFailureMessage(payload, 'Recovery');
            setActionMessage(failureMessage ?? `Recovery finished: ${numberOrZero(payload.recovered_count)} operation(s) applied · ${numberOrZero(payload.failed_count)} failed.`);
            if (failureMessage) setError(failureMessage);
            setPendingOperationId(null);
            await refreshQueue({ preserveActionMessage: true });
        } catch (err) {
            if (controller.signal.aborted || requestGenerationRef.current !== generation) return;
            setPendingOperationId(null);
            setError(err instanceof Error ? err.message : 'Graph write queue recovery failed.');
        }
    }, [limitInput, refreshQueue, requestQueue]);

    const runRetry = useCallback(async (operationId: string) => {
        const generation = requestGenerationRef.current + 1;
        requestGenerationRef.current = generation;
        abortRef.current?.abort();
        const controller = new AbortController();
        abortRef.current = controller;
        setPendingOperationId(operationId);
        setActionMessage(null);
        setError(null);
        try {
            const payload = await requestQueue<GraphWriteActionResponse>(
                '/v1/graph/write-queue/retry',
                {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ operation_id: operationId }),
                },
                generation,
                controller.signal,
            );
            if (payload === null) return;
            const failureMessage = actionFailureMessage(payload, 'Retry');
            setActionMessage(failureMessage ?? `Retry finished for ${payload.operation_id ?? operationId} · ${numberOrZero(payload.failed_count)} failed.`);
            if (failureMessage) setError(failureMessage);
            setPendingOperationId(null);
            await refreshQueue({ preserveActionMessage: true });
        } catch (err) {
            if (controller.signal.aborted || requestGenerationRef.current !== generation) return;
            setPendingOperationId(null);
            setError(err instanceof Error ? err.message : 'Graph write queue retry failed.');
        }
    }, [refreshQueue, requestQueue]);

    const queue = queueResponse?.queue;
    const entries = queue?.entries ?? [];
    const isBusy = loadState === 'loading' || pendingOperationId !== null;
    const writesDisabled = isBusy || !canRequestWrites || queue?.enabled !== true;
    const recoverDisabled = writesDisabled || numberOrZero(queue?.pending_count) === 0;

    return (
        <section className="card" style={{ marginBottom: 'var(--space-4)' }} aria-labelledby="graph-write-queue-title">
            <div className="card-header">
                <div>
                    <h3 id="graph-write-queue-title">Graph Write Queue</h3>
                    <p style={{ fontSize: 'var(--text-sm)' }}>
                        Tenant-scoped durable graph write status, recovery, and failed-operation retry.
                    </p>
                </div>
                {queueResponse && (
                    <span className={`badge ${statusBadgeClass(queueResponse.status)}`}>
                        {queueResponse.status ?? 'unknown'}
                    </span>
                )}
            </div>

            {!isReady || !tenantId.trim() ? (
                <div className="config-alert config-alert-warning">Select an authorized tenant to inspect the graph write queue.</div>
            ) : null}
            {error && <div className="config-alert config-alert-error" role="alert">{error}</div>}
            {actionMessage && <div className="config-alert config-alert-info">{actionMessage}</div>}

            <div style={{ display: 'flex', gap: 'var(--space-3)', flexWrap: 'wrap', alignItems: 'end' }}>
                <div className="form-group" style={{ minWidth: 140 }}>
                    <label className="form-label" htmlFor="graph-write-queue-limit">Recovery limit</label>
                    <input
                        id="graph-write-queue-limit"
                        className="form-input"
                        type="number"
                        min="1"
                        max="100"
                        value={limitInput}
                        onChange={(event) => setLimitInput(event.target.value)}
                    />
                </div>
                <button type="button" className="btn btn-secondary" onClick={() => void refreshQueue()} disabled={isBusy || !tenantId.trim()}>
                    Refresh
                </button>
                <button type="button" className="btn btn-primary" onClick={runRecover} disabled={recoverDisabled}>
                    Recover pending
                </button>
            </div>

            {queue && (
                <div style={{ marginTop: 'var(--space-3)' }}>
                    <p style={{ margin: 0 }}>
                        <strong>{queue.enabled ? 'Durable queue enabled' : 'Legacy audit status / durable queue disabled'}</strong>
                    </p>
                    <p style={{ margin: 'var(--space-1) 0', color: 'var(--color-text-secondary)' }}>{queueCountLabel(queue)}</p>
                    <p style={{ margin: 0, color: 'var(--color-text-tertiary)', fontSize: 'var(--text-sm)' }}>
                        Scope: {queue.count_scope ?? 'unknown'} · Limit: {queue.limit ?? 'default'}{queue.truncated ? ' · truncated' : ''}
                    </p>
                </div>
            )}

            {loadState === 'loading' && <p>Loading graph write queue...</p>}

            {loadState !== 'loading' && entries.length === 0 && queue && (
                <p style={{ color: 'var(--color-text-secondary)' }}>No queued graph write operations for this tenant.</p>
            )}

            {entries.length > 0 && (
                <div style={{ overflowX: 'auto', marginTop: 'var(--space-3)' }}>
                    <table className="data-table">
                        <thead>
                            <tr>
                                <th>Operation</th>
                                <th>Type</th>
                                <th>Status</th>
                                <th>Attempts</th>
                                <th>Error</th>
                                <th>Action</th>
                            </tr>
                        </thead>
                        <tbody>
                            {entries.map((entry) => {
                                const operationId = entry.operation_id ?? 'unknown-operation';
                                const failed = entry.status === 'failed';
                                const rowBusy = pendingOperationId === operationId;
                                return (
                                    <tr key={operationId}>
                                        <td><code>{operationId}</code></td>
                                        <td>{entry.operation_type ?? 'unknown'}</td>
                                        <td><span className={`badge ${statusBadgeClass(entry.status)}`}>{entry.status ?? 'unknown'}</span></td>
                                        <td>{numberOrZero(entry.attempts)}</td>
                                        <td>{safeEntryError(entry.error) ?? '—'}</td>
                                        <td>
                                            <button
                                                type="button"
                                                className="btn btn-secondary"
                                                onClick={() => void runRetry(operationId)}
                                                disabled={!failed || writesDisabled || rowBusy}
                                            >
                                                {rowBusy ? 'Retrying...' : 'Retry failed'}
                                            </button>
                                        </td>
                                    </tr>
                                );
                            })}
                        </tbody>
                    </table>
                </div>
            )}
        </section>
    );
}
