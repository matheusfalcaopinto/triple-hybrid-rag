import { useState, useEffect, useRef, useCallback } from 'react';
import { readSseMessages, resolveApiUrl, tenantRequestHeaders } from '../hooks/apiUtils';
import { useTenant } from '../context/useTenant';

interface GpuStats {
    available: boolean;
    device_index: number;
    memory_utilization_mb: number;
    gpu_utilization_pct: number;
    temperature_c: number;
}

function formatMemoryMB(mb: number): string {
    if (mb >= 1024) {
        return `${(mb / 1024).toFixed(1)} GB`;
    }
    return `${mb.toFixed(0)} MB`;
}

function utilizationColor(pct: number): string {
    if (pct >= 80) return 'var(--color-error)';
    if (pct >= 50) return 'var(--color-warning, #f59e0b)';
    return 'var(--color-success)';
}

function temperatureColor(celsius: number): string {
    if (celsius >= 80) return 'var(--color-error)';
    if (celsius >= 65) return 'var(--color-warning, #f59e0b)';
    return 'var(--color-success)';
}

export function GPUTelemetry() {
    const { tenantId } = useTenant();
    const [devices, setDevices] = useState<GpuStats[]>([]);
    const [connected, setConnected] = useState(false);
    const [error, setError] = useState<string | null>(null);
    const [unavailable, setUnavailable] = useState<string | null>(null);
    const abortRef = useRef<AbortController | null>(null);
    const reconnectTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
    const unavailableReasonRef = useRef<string | null>(null);
    const connectRef = useRef<() => void>(() => {});

    const cleanup = useCallback(() => {
        if (reconnectTimerRef.current) {
            clearTimeout(reconnectTimerRef.current);
            reconnectTimerRef.current = null;
        }
        abortRef.current?.abort();
        abortRef.current = null;
    }, []);

    const scheduleReconnect = useCallback(() => {
        if (unavailableReasonRef.current) {
            setError(null);
            return;
        }
        setError('Connection lost. Reconnecting...');
        reconnectTimerRef.current = setTimeout(() => {
            setError(null);
            connectRef.current();
        }, 3000);
    }, []);

    const connect = useCallback(() => {
        cleanup();
        const controller = new AbortController();
        abortRef.current = controller;

        void (async () => {
            try {
                const response = await fetch(resolveApiUrl('/v1/telemetry/gpu'), {
                    headers: tenantRequestHeaders(tenantId),
                    credentials: 'include',
                    signal: controller.signal,
                });
                if (!response.ok) {
                    throw new Error(`GPU telemetry request failed with ${response.status}`);
                }

                setConnected(true);
                setError(null);

                await readSseMessages(response, (message) => {
                    if (message.event === 'error') {
                        let reason: string | null = null;
                        try {
                            const payload = JSON.parse(message.data) as { reason?: unknown };
                            reason = typeof payload.reason === 'string' ? payload.reason : null;
                        } catch {
                            reason = null;
                        }
                        if (reason) {
                            unavailableReasonRef.current = reason;
                            setDevices([]);
                            setError(null);
                            setUnavailable(reason);
                            controller.abort();
                        }
                        return;
                    }

                    try {
                        const data = JSON.parse(message.data) as GpuStats;
                        if (data.available) {
                            setConnected(true);
                            setError(null);
                            unavailableReasonRef.current = null;
                            setUnavailable(null);
                            setDevices((prev) => {
                                const existing = prev.findIndex(
                                    (d) => d.device_index === data.device_index,
                                );
                                if (existing >= 0) {
                                    const next = [...prev];
                                    next[existing] = data;
                                    return next;
                                }
                                return [...prev, data].sort(
                                    (a, b) => a.device_index - b.device_index,
                                );
                            });
                        }
                    } catch {
                        // malformed message, skip
                    }
                });

                if (!controller.signal.aborted) {
                    setConnected(false);
                    scheduleReconnect();
                }
            } catch {
                if (controller.signal.aborted) return;
                setConnected(false);
                scheduleReconnect();
            } finally {
                if (abortRef.current === controller) {
                    abortRef.current = null;
                }
            }
        })();
    }, [cleanup, scheduleReconnect, tenantId]);

    useEffect(() => {
        connectRef.current = connect;
    }, [connect]);

    useEffect(() => {
        connect();
        return cleanup;
    }, [connect, cleanup]);

    return (
        <div className="gpu-telemetry animate-fadeIn">
            <div className="config-header">
                <div className="config-header-info">
                    <h2>GPU Telemetry</h2>
                    <p>Real-time GPU utilization, memory, and temperature monitoring</p>
                </div>
                <div className="config-header-actions">
                    <span
                        className={`badge ${connected ? 'badge-success' : 'badge-error'}`}
                    >
                        {connected ? 'Connected' : 'Disconnected'}
                    </span>
                </div>
            </div>

            {unavailable && (
                <div
                    className="config-alert config-alert-info"
                    style={{ marginTop: 'var(--space-4)' }}
                >
                    <svg
                        width="16"
                        height="16"
                        viewBox="0 0 24 24"
                        fill="none"
                        stroke="currentColor"
                        strokeWidth="2"
                    >
                        <title>Info</title>
                        <circle cx="12" cy="12" r="10" />
                        <line x1="12" y1="16" x2="12" y2="12" />
                        <line x1="12" y1="8" x2="12.01" y2="8" />
                    </svg>
                    GPU telemetry unavailable: {unavailable}
                </div>
            )}

            {error && !unavailable && (
                <div
                    className="config-alert config-alert-error"
                    style={{ marginTop: 'var(--space-4)' }}
                >
                    <svg
                        width="16"
                        height="16"
                        viewBox="0 0 24 24"
                        fill="none"
                        stroke="currentColor"
                        strokeWidth="2"
                    >
                        <title>Error</title>
                        <circle cx="12" cy="12" r="10" />
                        <line x1="15" y1="9" x2="9" y2="15" />
                        <line x1="9" y1="9" x2="15" y2="15" />
                    </svg>
                    {error}
                </div>
            )}

            {!unavailable && devices.length === 0 && !error && (
                <div className="empty-state" style={{ marginTop: 'var(--space-8)' }}>
                    <svg
                        width="48"
                        height="48"
                        viewBox="0 0 24 24"
                        fill="none"
                        stroke="currentColor"
                        strokeWidth="1.5"
                    >
                        <title>GPU</title>
                        <rect x="2" y="3" width="20" height="14" rx="2" />
                        <line x1="8" y1="21" x2="16" y2="21" />
                        <line x1="12" y1="17" x2="12" y2="21" />
                    </svg>
                    <p>Waiting for GPU data...</p>
                </div>
            )}

            {devices.length > 0 && (
                <div
                    className="gpu-devices-grid"
                    style={{
                        display: 'grid',
                        gridTemplateColumns: 'repeat(auto-fill, minmax(280px, 1fr))',
                        gap: 'var(--space-4)',
                        marginTop: 'var(--space-6)',
                    }}
                >
                    {devices.map((device) => (
                        <div key={device.device_index} className="card">
                            <div className="card-header">
                                <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-3)' }}>
                                    <svg
                                        width="20"
                                        height="20"
                                        viewBox="0 0 24 24"
                                        fill="none"
                                        stroke="currentColor"
                                        strokeWidth="2"
                                    >
                                        <title>GPU device</title>
                                        <rect x="2" y="3" width="20" height="14" rx="2" />
                                        <line x1="8" y1="21" x2="16" y2="21" />
                                        <line x1="12" y1="17" x2="12" y2="21" />
                                    </svg>
                                    <h3 style={{ margin: 0 }}>GPU {device.device_index}</h3>
                                </div>
                                <span className="badge badge-info">
                                    {connected ? 'Live' : 'Stale'}
                                </span>
                            </div>

                            <div className="gpu-stat-list" style={{ padding: 'var(--space-4)' }}>
                                <div className="gpu-stat-row">
                                    <span className="gpu-stat-label">Utilization</span>
                                    <span
                                        className="gpu-stat-value"
                                        style={{
                                            color: utilizationColor(device.gpu_utilization_pct),
                                            fontWeight: 600,
                                        }}
                                    >
                                        {device.gpu_utilization_pct}%
                                    </span>
                                </div>
                                <div
                                    style={{
                                        height: 6,
                                        background: 'var(--color-bg-tertiary)',
                                        borderRadius: 'var(--radius-full)',
                                        margin: 'var(--space-2) 0 var(--space-3)',
                                        overflow: 'hidden',
                                    }}
                                >
                                    <div
                                        style={{
                                            height: '100%',
                                            width: `${Math.min(device.gpu_utilization_pct, 100)}%`,
                                            background: utilizationColor(
                                                device.gpu_utilization_pct,
                                            ),
                                            borderRadius: 'var(--radius-full)',
                                            transition: 'width 0.5s ease',
                                        }}
                                    />
                                </div>

                                <div className="gpu-stat-row">
                                    <span className="gpu-stat-label">Memory Used</span>
                                    <span className="gpu-stat-value">
                                        {formatMemoryMB(device.memory_utilization_mb)}
                                    </span>
                                </div>

                                <div className="gpu-stat-row">
                                    <span className="gpu-stat-label">Temperature</span>
                                    <span
                                        className="gpu-stat-value"
                                        style={{
                                            color: temperatureColor(device.temperature_c),
                                            fontWeight: 600,
                                        }}
                                    >
                                        {device.temperature_c}°C
                                    </span>
                                </div>
                            </div>
                        </div>
                    ))}
                </div>
            )}
        </div>
    );
}
