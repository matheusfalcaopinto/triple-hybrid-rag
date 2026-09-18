import { useCallback, useEffect, useRef, useState } from 'react';
import {
    mergeHeaders,
    readSseMessages,
    resolveApiUrl,
    tenantRequestHeaders,
} from '../hooks/apiUtils';
import { useOperationalStatus } from '../hooks/useApi';
import type { DualPlatformPlatformsResponse, DualPlatformRunResponse } from '../hooks/useApi';
import { useTenant } from '../context/useTenant';
import { WorkforcePanel } from './WorkforcePanel';
import { AdversarialPanel } from './AdversarialPanel';
import { AutonomousLoopPanel } from './AutonomousLoopPanel';

const AGENTS = [
    { value: 'default' as const, label: 'Default' },
    { value: 'researcher' as const, label: 'Researcher' },
    { value: 'critic' as const, label: 'Critic' },
] as const;

type AgentKey = (typeof AGENTS)[number]['value'];

interface ChatMessage {
    id: string;
    role: 'user' | 'agent';
    content: string;
    agentName?: string;
    timestamp: number;
}

function streamEndpoint(query: string, agent: AgentKey, threadId: string): string {
    const params = new URLSearchParams({ query, agent });
    const trimmedThreadId = threadId.trim();
    if (trimmedThreadId) params.set('thread_id', trimmedThreadId);
    return `/v1/chat/stream?${params.toString()}`;
}

function tenantScopedThreadId(tenantId: string | null | undefined): string {
    const tenantSegment = (tenantId?.trim() || 'unassigned')
        .replace(/[^A-Za-z0-9._:-]/g, '-')
        .slice(0, 96) || 'unassigned';
    return `chat-dashboard-thread:${tenantSegment}`;
}

function parseSsePayload(data: string): Record<string, unknown> {
    try {
        const parsed = JSON.parse(data);
        return parsed && typeof parsed === 'object' ? parsed as Record<string, unknown> : {};
    } catch {
        return {};
    }
}


function agentErrorMessage(payload: Record<string, unknown>): string {
    if (payload.reason === 'agent_disabled') {
        return 'Agent mode is disabled for this tenant. Enable rag_agentic_rag_enabled before using Researcher or Critic.';
    }
    const reason = typeof payload.reason === 'string' ? payload.reason : undefined;
    const error = typeof payload.error === 'string' ? payload.error : undefined;
    return [reason, error].filter(Boolean).join(': ') || 'SSE connection failed. The chat backend may be unavailable.';
}

function metadataValue(payload: Record<string, unknown>, key: string): string | null {
    const direct = payload[key];
    if (typeof direct === 'string' && direct.trim()) return direct;
    const metadata = payload.metadata;
    if (metadata && typeof metadata === 'object') {
        const nested = (metadata as Record<string, unknown>)[key];
        if (typeof nested === 'string' && nested.trim()) return nested;
    }
    const streamMetadata = payload.stream_metadata;
    if (streamMetadata && typeof streamMetadata === 'object') {
        const nested = (streamMetadata as Record<string, unknown>)[key];
        if (typeof nested === 'string' && nested.trim()) return nested;
    }
    return null;
}

function metadataFlag(payload: Record<string, unknown>, key: string): boolean {
    if (payload[key] === true) return true;
    const metadata = payload.metadata;
    if (metadata && typeof metadata === 'object' && (metadata as Record<string, unknown>)[key] === true) {
        return true;
    }
    const streamMetadata = payload.stream_metadata;
    return Boolean(streamMetadata && typeof streamMetadata === 'object' && (streamMetadata as Record<string, unknown>)[key] === true);
}

function asRecord(value: unknown): Record<string, unknown> {
    return value && typeof value === 'object' && !Array.isArray(value) ? value as Record<string, unknown> : {};
}

function scalarText(value: unknown, fallback = 'not reported'): string {
    if (typeof value === 'string' && value.trim()) return value;
    if (typeof value === 'number' || typeof value === 'boolean') return String(value);
    return fallback;
}

interface DualPlatformResultRow {
    platform: string;
    taskId: string;
    status: string;
    error: string;
}

function dualPlatformRows(result: DualPlatformRunResponse): DualPlatformResultRow[] {
    const body = asRecord(result.result);
    const canonicalResults = body.results;
    if (!Array.isArray(canonicalResults)) return [];
    return canonicalResults.map((item) => {
        const record = asRecord(item);
        const success = record.success;
        const status = success === true ? 'completed' : success === false ? 'failed' : scalarText(record.status);
        const error = typeof record.error === 'string' && record.error.trim()
            ? record.error
            : success === false
                ? 'not reported'
                : 'none';
        return {
            platform: scalarText(record.platform),
            taskId: scalarText(record.task_id),
            status,
            error,
        };
    });
}

function dualPlatformSummary(result: DualPlatformRunResponse): string {
    const body = asRecord(result.result);
    const rows = dualPlatformRows(result);
    const status = body.success === true ? 'completed' : body.success === false ? 'failed' : scalarText(body.status, 'unknown');
    return `${status} · ${rows.length} platform result${rows.length === 1 ? '' : 's'}`;
}

let _msgCounter = 0;
function nextMsgId(): string {
    _msgCounter += 1;
    return `msg_${_msgCounter}_${Date.now()}`;
}

function messageBubbleStyle(role: 'user' | 'agent'): React.CSSProperties {
    const isUser = role === 'user';
    return {
        maxWidth: '80%',
        padding: 'var(--space-3) var(--space-5)',
        borderRadius: isUser
            ? 'var(--radius-xl) var(--radius-xl) var(--radius-sm) var(--radius-xl)'
            : 'var(--radius-xl) var(--radius-xl) var(--radius-xl) var(--radius-sm)',
        background: isUser ? 'var(--color-accent-gradient)' : 'var(--color-bg-tertiary)',
        border: isUser ? 'none' : '1px solid var(--color-border)',
        color: isUser ? 'white' : 'var(--color-text-primary)',
        fontSize: 'var(--text-sm)',
        lineHeight: 1.7,
        alignSelf: isUser ? 'flex-end' : 'flex-start',
        whiteSpace: 'pre-wrap',
        wordBreak: 'break-word',
        boxShadow: isUser ? 'var(--shadow-md)' : 'none',
    };
}

function MessageBubble({ message }: { message: ChatMessage }) {
    const isUser = message.role === 'user';
    return (
        <div
            style={{
                display: 'flex',
                flexDirection: 'column',
                alignItems: isUser ? 'flex-end' : 'flex-start',
                marginBottom: 'var(--space-3)',
            }}
        >
            {!isUser && message.agentName && (
                <span
                    style={{
                        fontSize: 'var(--text-xs)',
                        color: 'var(--color-accent-secondary)',
                        fontWeight: 600,
                        marginLeft: 'var(--space-1)',
                        marginBottom: 'var(--space-1)',
                        letterSpacing: '0.05em',
                    }}
                >
                    {message.agentName}
                </span>
            )}
            <div style={messageBubbleStyle(message.role)}>
                {message.content}
            </div>
        </div>
    );
}

export function BidirectionalChat() {
    const { tenantId } = useTenant();
    const {
        loading: dualPlatformLoading,
        error: dualPlatformError,
        getDualPlatformPlatforms,
        runDualPlatform,
    } = useOperationalStatus();
    const [agent, setAgent] = useState<AgentKey>('default');
    const [messages, setMessages] = useState<ChatMessage[]>([]);
    const [inputText, setInputText] = useState('');
    const [streaming, setStreaming] = useState(false);
    const [error, setError] = useState<string | null>(null);
    const [threadId, setThreadId] = useState(() => tenantScopedThreadId(tenantId));
    const [streamMetadata, setStreamMetadata] = useState<Record<string, string>>({});
    const [dualPlatform, setDualPlatform] = useState<DualPlatformPlatformsResponse | null>(null);
    const [dualPlatformResult, setDualPlatformResult] = useState<DualPlatformRunResponse | null>(null);
    const [dualPlatformObjective, setDualPlatformObjective] = useState('Compare a planner and critic view of the current tenant question.');

    const streamingContentRef = useRef('');
    const abortRef = useRef<AbortController | null>(null);
    const messagesEndRef = useRef<HTMLDivElement>(null);
    const inputRef = useRef<HTMLInputElement>(null);
    const tenantGenerationRef = useRef(0);
    const currentTenantRef = useRef(tenantId);

    const isCurrentTenantRequest = useCallback((generation: number, requestTenantId: string | null | undefined) => (
        generation === tenantGenerationRef.current && requestTenantId === currentTenantRef.current
    ), []);

    // biome-ignore lint/correctness/useExhaustiveDependencies: dependency signals intent to scroll on message changes
    useEffect(() => {
        messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
    }, [messages]);

    useEffect(() => {
        inputRef.current?.focus();
    }, []);

    const closeStream = useCallback(() => {
        abortRef.current?.abort();
        abortRef.current = null;
    }, []);

    useEffect(() => {
        return () => closeStream();
    }, [closeStream]);

    useEffect(() => {
        currentTenantRef.current = tenantId;
        tenantGenerationRef.current += 1;
        closeStream();
        streamingContentRef.current = '';
        setMessages([]);
        setInputText('');
        setStreaming(false);
        setError(null);
        setThreadId(tenantScopedThreadId(tenantId));
        setStreamMetadata({});
        setDualPlatform(null);
        setDualPlatformResult(null);
    }, [closeStream, tenantId]);

    const refreshDualPlatforms = useCallback(async () => {
        const requestTenantId = tenantId;
        const requestGeneration = tenantGenerationRef.current;
        const result = await getDualPlatformPlatforms();
        if (result && isCurrentTenantRequest(requestGeneration, requestTenantId)) {
            setDualPlatform(result);
        }
    }, [getDualPlatformPlatforms, isCurrentTenantRequest, tenantId]);

    useEffect(() => {
        void refreshDualPlatforms();
    }, [refreshDualPlatforms]);

    const agentLabel = useCallback((agentKey: AgentKey) => (
        AGENTS.find((candidate) => candidate.value === agentKey)?.label
    ), []);

    const upsertStreamingMessage = useCallback((content: string, agentKey: AgentKey) => {
        setMessages((prev) => {
            const copy = [...prev];
            const lastIdx = copy.length - 1;
            if (lastIdx >= 0 && copy[lastIdx].id === '__streaming__') {
                copy[lastIdx] = {
                    ...copy[lastIdx],
                    content,
                };
            } else {
                copy.push({
                    id: '__streaming__',
                    role: 'agent',
                    content,
                    agentName: agentLabel(agentKey),
                    timestamp: Date.now(),
                });
            }
            return copy;
        });
    }, [agentLabel]);

    const discardStreamingMessage = useCallback(() => {
        setMessages((prev) => {
            const lastIdx = prev.length - 1;
            if (lastIdx < 0 || prev[lastIdx].id !== '__streaming__') return prev;
            return prev.slice(0, lastIdx);
        });
    }, []);

    const finalizeStreamingMessage = useCallback((content: string, agentKey: AgentKey, replaceExisting = false) => {
        setMessages((prev) => {
            const copy = [...prev];
            const lastIdx = copy.length - 1;
            if (lastIdx >= 0 && copy[lastIdx].id === '__streaming__') {
                if (!content && replaceExisting) {
                    return copy.slice(0, lastIdx);
                }
                if (!content) return prev;
                copy[lastIdx] = {
                    ...copy[lastIdx],
                    id: nextMsgId(),
                    content,
                };
                return copy;
            }
            if (!content) return prev;
            copy.push({
                id: nextMsgId(),
                role: 'agent',
                content,
                agentName: agentLabel(agentKey),
                timestamp: Date.now(),
            });
            return copy;
        });
    }, [agentLabel]);

    const startSSEStream = useCallback(
        async (query: string, agentKey: AgentKey) => {
            closeStream();
            setError(null);

            streamingContentRef.current = '';

            const controller = new AbortController();
            abortRef.current = controller;
            const requestTenantId = tenantId;
            const requestGeneration = tenantGenerationRef.current;
            const requestThreadId = threadId;
            let discardPartial = false;
            const isCurrentStream = () => (
                !controller.signal.aborted && isCurrentTenantRequest(requestGeneration, requestTenantId)
            );

            try {
                const response = await fetch(resolveApiUrl(streamEndpoint(query, agentKey, requestThreadId)), {
                    method: 'GET',
                    credentials: 'include',
                    headers: mergeHeaders(
                        { Accept: 'text/event-stream' },
                        tenantRequestHeaders(tenantId),
                    ),
                    signal: controller.signal,
                });
                if (!response.ok) {
                    throw new Error(`HTTP ${response.status}`);
                }

                await readSseMessages(response, ({ event, data }) => {
                    if (!isCurrentStream()) return;
                    const payload = parseSsePayload(data);
                    const payloadEvent = typeof payload.event === 'string' ? payload.event : null;
                    const messageEvent = payloadEvent || event;
                    if (messageEvent === 'metadata') {
                        const nextThreadId = metadataValue(payload, 'thread_id');
                        const checkpointBackend = metadataValue(payload, 'checkpoint_backend');
                        setStreamMetadata({
                            ...(nextThreadId ? { thread_id: nextThreadId } : {}),
                            ...(checkpointBackend ? { checkpoint_backend: checkpointBackend } : {}),
                        });
                        return;
                    }
                    if (messageEvent === 'token') {
                        const token = payload.token;
                        if (typeof token !== 'string') return;
                        streamingContentRef.current += token;
                        upsertStreamingMessage(streamingContentRef.current, agentKey);
                        return;
                    }
                    if (messageEvent === 'complete') {
                        const nextThreadId = metadataValue(payload, 'thread_id');
                        const checkpointBackend = metadataValue(payload, 'checkpoint_backend');
                        setStreamMetadata({
                            ...(nextThreadId ? { thread_id: nextThreadId } : {}),
                            ...(checkpointBackend ? { checkpoint_backend: checkpointBackend } : {}),
                        });
                        const answer = typeof payload.answer === 'string'
                            ? payload.answer
                            : streamingContentRef.current;
                        finalizeStreamingMessage(answer, agentKey, metadataFlag(payload, 'replace_provisional'));
                        streamingContentRef.current = '';
                    }
                    if (messageEvent === 'error') {
                        discardPartial = metadataFlag(payload, 'discard_partial');
                        if (discardPartial) {
                            discardStreamingMessage();
                            streamingContentRef.current = '';
                        }
                        throw new Error(agentErrorMessage(payload));
                    }
                });
            } catch (err) {
                if (isCurrentStream()) {
                    const partial = streamingContentRef.current;
                    if (discardPartial) {
                        discardStreamingMessage();
                    } else if (partial) {
                        finalizeStreamingMessage(partial, agentKey);
                    }
                    streamingContentRef.current = '';
                    setError(discardPartial
                        ? err instanceof Error
                            ? err.message
                            : 'SSE connection failed. The chat backend may be unavailable.'
                        : partial
                            ? 'Streaming stopped before completion. Partial response was preserved.'
                            : err instanceof Error
                                ? err.message
                                : 'SSE connection failed. The chat backend may be unavailable.');
                }
            } finally {
                if (abortRef.current === controller) {
                    abortRef.current = null;
                }
                if (isCurrentTenantRequest(requestGeneration, requestTenantId)) {
                    setStreaming(false);
                }
            }
        },
        [closeStream, discardStreamingMessage, finalizeStreamingMessage, isCurrentTenantRequest, tenantId, threadId, upsertStreamingMessage],
    );

    const handleSend = useCallback(() => {
        const trimmed = inputText.trim();
        if (!trimmed || streaming) return;

        const userMsg: ChatMessage = {
            id: nextMsgId(),
            role: 'user',
            content: trimmed,
            timestamp: Date.now(),
        };

        setMessages((prev) => [...prev, userMsg]);
        setInputText('');
        setStreaming(true);
        setError(null);

        void startSSEStream(trimmed, agent);
    }, [inputText, streaming, agent, startSSEStream]);

    const handleKeyDown = useCallback(
        (e: React.KeyboardEvent<HTMLInputElement>) => {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                handleSend();
            }
        },
        [handleSend],
    );

    const handleClear = useCallback(() => {
        closeStream();
        setMessages([]);
        setStreaming(false);
        setError(null);
        streamingContentRef.current = '';
        inputRef.current?.focus();
    }, [closeStream]);

    const handleAgentChange = useCallback(
        (nextAgent: AgentKey) => {
            if (streaming) return;
            setAgent(nextAgent);
        },
        [streaming],
    );

    const handleDualPlatformRun = useCallback(async () => {
        const platforms = dualPlatform?.platforms ?? [];
        const selected = platforms.slice(0, 2);
        if (selected.length === 0) {
            setError('No dual-platform handler is available for this tenant.');
            return;
        }
        const requestTenantId = tenantId;
        const requestGeneration = tenantGenerationRef.current;
        const requestThreadId = threadId;
        const result = await runDualPlatform({
            tasks: selected.map((platform, index) => ({
                task_id: `chat:${platform}:${Date.now()}:${index}`,
                platform,
                objective: dualPlatformObjective.trim() || 'Compare the current tenant question.',
                payload: { thread_id: requestThreadId, active_agent: agent },
                metadata: { submitted_from: 'bidirectional_chat' },
            })),
            metadata: { submitted_from: 'bidirectional_chat', thread_id: requestThreadId },
        });
        if (!result || !isCurrentTenantRequest(requestGeneration, requestTenantId)) return;
        setDualPlatformResult(result);
    }, [agent, dualPlatform?.platforms, dualPlatformObjective, isCurrentTenantRequest, runDualPlatform, tenantId, threadId]);

    return (
        <div className="animate-fadeIn">
            <div
                className="page-header"
                style={{
                    display: 'flex',
                    justifyContent: 'space-between',
                    alignItems: 'flex-start',
                    gap: 'var(--space-4)',
                }}
            >
                <div>
                    <h2>Bidirectional Chat</h2>
                    <p>Multi-agent conversation with streaming responses</p>
                </div>
                {messages.length > 0 && (
                    <button
                        type="button"
                        className="btn btn-secondary"
                        onClick={handleClear}
                        disabled={streaming}
                        style={{ flexShrink: 0 }}
                    >
                        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                            <title>Clear chat</title>
                            <polyline points="3 6 5 6 21 6" />
                            <path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2" />
                        </svg>
                        Clear
                    </button>
                )}
            </div>

            <div className="card" style={{ marginBottom: 'var(--space-4)' }}>
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 'var(--space-4)', alignItems: 'end' }}>
                    <div className="form-group" style={{ marginBottom: 0 }}>
                        <label className="form-label" htmlFor="chat-thread-id">Thread replay ID</label>
                        <input
                            id="chat-thread-id"
                            className="form-input"
                            value={threadId}
                            onChange={(event) => setThreadId(event.target.value)}
                            disabled={streaming}
                            placeholder="Stable thread id for agent checkpoint replay"
                        />
                    </div>
                    <div style={{ fontSize: 'var(--text-sm)', color: 'var(--color-text-tertiary)' }}>
                        Reuse this ID to resume a checkpointed Researcher/Critic thread. Backend: {streamMetadata.checkpoint_backend || 'not reported'}.
                    </div>
                </div>
            </div>

            <nav className="tabs" style={{ marginBottom: 'var(--space-4)' }}>
                {AGENTS.map((a) => (
                    <button
                        key={a.value}
                        type="button"
                        className={`tab${agent === a.value ? ' active' : ''}`}
                        onClick={() => handleAgentChange(a.value)}
                        disabled={streaming}
                    >
                        {a.value === 'researcher' && (
                            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" style={{ marginRight: 'var(--space-1)', verticalAlign: 'middle' }}>
                                <title>Researcher</title>
                                <circle cx="11" cy="11" r="8" />
                                <line x1="21" y1="21" x2="16.65" y2="16.65" />
                            </svg>
                        )}
                        {a.value === 'critic' && (
                            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" style={{ marginRight: 'var(--space-1)', verticalAlign: 'middle' }}>
                                <title>Critic</title>
                                <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
                                <polyline points="14 2 14 8 20 8" />
                                <line x1="16" y1="13" x2="8" y2="13" />
                                <line x1="16" y1="17" x2="8" y2="17" />
                            </svg>
                        )}
                        {a.value === 'default' && (
                            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" style={{ marginRight: 'var(--space-1)', verticalAlign: 'middle' }}>
                                <title>Default</title>
                                <path d="M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z" />
                                <path d="M19 10v2a7 7 0 0 1-14 0v-2" />
                                <line x1="12" y1="19" x2="12" y2="23" />
                                <line x1="8" y1="23" x2="16" y2="23" />
                            </svg>
                        )}
                        {a.label}
                    </button>
                ))}
            </nav>

            <div className="card" style={{ marginBottom: 'var(--space-4)' }}>
                <div className="card-header">
                    <div>
                        <h3 className="card-title">Dual-platform execution</h3>
                        <p style={{ fontSize: 'var(--text-sm)', color: 'var(--color-text-tertiary)', marginTop: 'var(--space-1)' }}>
                            Uses /v1/agents/dual-platform with server-resolved tenant and subject. Runs only when explicitly submitted.
                        </p>
                    </div>
                    <button
                        type="button"
                        className="btn btn-secondary btn-sm"
                        onClick={() => void refreshDualPlatforms()}
                        disabled={dualPlatformLoading || streaming}
                    >
                        Refresh platforms
                    </button>
                </div>
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 'var(--space-4)', alignItems: 'end' }}>
                    <label className="form-group" style={{ marginBottom: 0 }}>
                        <span className="form-label">Objective</span>
                        <input
                            className="form-input"
                            value={dualPlatformObjective}
                            onChange={(event) => setDualPlatformObjective(event.target.value)}
                            disabled={dualPlatformLoading || streaming}
                        />
                    </label>
                    <div style={{ fontSize: 'var(--text-sm)', color: 'var(--color-text-tertiary)' }}>
                        Enabled: {dualPlatform?.enabled === true ? 'yes' : dualPlatform?.enabled === false ? 'no' : 'not loaded'} · Platforms: {dualPlatform?.platforms.join(', ') || 'none reported'}
                    </div>
                    <button
                        type="button"
                        className="btn btn-primary"
                        onClick={() => void handleDualPlatformRun()}
                        disabled={dualPlatformLoading || streaming || !(dualPlatform?.enabled && dualPlatform.platforms.length > 0)}
                    >
                        Run dual-platform
                    </button>
                </div>
                {dualPlatformError && (
                    <div className="config-alert config-alert-error" style={{ marginTop: 'var(--space-3)' }}>
                        {dualPlatformError}
                    </div>
                )}
                {dualPlatformResult && (
                    <div style={{ marginTop: 'var(--space-3)' }}>
                        <div className={`config-alert ${asRecord(dualPlatformResult.result).success === false ? 'config-alert-error' : 'config-alert-success'}`}>
                            Dual-platform run {dualPlatformSummary(dualPlatformResult)}
                        </div>
                        {dualPlatformRows(dualPlatformResult).length > 0 ? (
                            <div className="data-table-container" style={{ marginTop: 'var(--space-3)' }}>
                                <table className="data-table">
                                    <thead>
                                        <tr>
                                            <th>Platform</th>
                                            <th>Task ID</th>
                                            <th>Status</th>
                                            <th>Error</th>
                                        </tr>
                                    </thead>
                                    <tbody>
                                        {dualPlatformRows(dualPlatformResult).map((row) => (
                                            <tr key={`${row.platform}:${row.taskId}`}>
                                                <td>{row.platform}</td>
                                                <td>{row.taskId}</td>
                                                <td>{row.status}</td>
                                                <td>{row.error}</td>
                                            </tr>
                                        ))}
                                    </tbody>
                                </table>
                            </div>
                        ) : (
                            <p className="empty-state" style={{ marginTop: 'var(--space-3)' }}>No platform results were returned.</p>
                        )}
                        <details style={{ marginTop: 'var(--space-3)' }}>
                            <summary>Execution details</summary>
                            <pre className="ops-redaction-result" style={{ marginTop: 'var(--space-3)', maxHeight: 360, overflow: 'auto' }}>
                                {JSON.stringify(dualPlatformResult.result, null, 2)}
                            </pre>
                        </details>
                    </div>
                )}
            </div>

            {error && (
                <div className="config-alert config-alert-error" style={{ marginBottom: 'var(--space-4)' }}>
                    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                        <title>Error</title>
                        <circle cx="12" cy="12" r="10" />
                        <line x1="15" y1="9" x2="9" y2="15" />
                        <line x1="9" y1="9" x2="15" y2="15" />
                    </svg>
                    {error}
                </div>
            )}

            <div
                className="card"
                style={{
                    display: 'flex',
                    flexDirection: 'column',
                    height: 'calc(100vh - 320px)',
                    minHeight: '400px',
                    padding: 0,
                    overflow: 'hidden',
                }}
            >
                <div
                    style={{
                        flex: 1,
                        overflowY: 'auto',
                        padding: 'var(--space-6)',
                        display: 'flex',
                        flexDirection: 'column',
                    }}
                >
                    {messages.length === 0 && !streaming ? (
                        <div
                            style={{
                                display: 'flex',
                                flexDirection: 'column',
                                alignItems: 'center',
                                justifyContent: 'center',
                                flex: 1,
                                color: 'var(--color-text-tertiary)',
                                gap: 'var(--space-4)',
                            }}
                        >
                            <svg
                                width="48"
                                height="48"
                                viewBox="0 0 24 24"
                                fill="none"
                                stroke="currentColor"
                                strokeWidth="1.5"
                                style={{ opacity: 0.4 }}
                            >
                                <title>Chat</title>
                                <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z" />
                            </svg>
                            <p style={{ fontSize: 'var(--text-sm)' }}>
                                Send a message to start a conversation with the{' '}
                                <strong style={{ color: 'var(--color-accent-secondary)' }}>
                                    {AGENTS.find((a) => a.value === agent)?.label}
                                </strong>{' '}
                                agent.
                            </p>
                        </div>
                    ) : (
                        messages.map((msg) => <MessageBubble key={msg.id} message={msg} />)
                    )}

                    {streaming && (
                        <div
                            style={{
                                display: 'flex',
                                alignItems: 'center',
                                gap: 'var(--space-2)',
                                padding: 'var(--space-3)',
                                color: 'var(--color-text-tertiary)',
                                fontSize: 'var(--text-sm)',
                            }}
                        >
                            <div className="spinner" style={{ width: 16, height: 16, borderWidth: 2 }} />
                            <span>Streaming response...</span>
                        </div>
                    )}

                    <div ref={messagesEndRef} />
                </div>

                <div
                    style={{
                        borderTop: '1px solid var(--color-border)',
                        padding: 'var(--space-4) var(--space-6)',
                        display: 'flex',
                        gap: 'var(--space-3)',
                        background: 'var(--color-bg-secondary)',
                        borderBottomLeftRadius: 'var(--radius-xl)',
                        borderBottomRightRadius: 'var(--radius-xl)',
                    }}
                >
                    <input
                        ref={inputRef}
                        className="form-input"
                        type="text"
                        placeholder={
                            streaming
                                ? 'Waiting for response...'
                                : `Ask the ${AGENTS.find((a) => a.value === agent)?.label} agent...`
                        }
                        value={inputText}
                        onChange={(e) => setInputText(e.target.value)}
                        onKeyDown={handleKeyDown}
                        disabled={streaming}
                        style={{ flex: 1 }}
                    />
                    <button
                        type="button"
                        className="btn btn-primary"
                        onClick={handleSend}
                        disabled={streaming || !inputText.trim()}
                        style={{ flexShrink: 0 }}
                    >
                        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                            <title>Send</title>
                            <line x1="22" y1="2" x2="11" y2="13" />
                            <polygon points="22 2 15 22 11 13 2 9 22 2" />
                        </svg>
                        Send
                    </button>
                </div>
            </div>

            <WorkforcePanel />
            <AdversarialPanel />
            <AutonomousLoopPanel />
        </div>
    );
}
