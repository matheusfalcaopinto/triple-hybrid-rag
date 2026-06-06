import { useCallback, useEffect, useRef, useState } from 'react';
import { V1_BASE } from '../hooks/apiUtils';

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

function streamUrl(query: string, agent: AgentKey): string {
    const base = new URL(`${V1_BASE}/chat/stream`, window.location.origin);
    base.searchParams.set('query', query);
    base.searchParams.set('agent', agent);
    return V1_BASE.startsWith('/') ? `${base.pathname}${base.search}` : base.toString();
}

function parseSsePayload(event: MessageEvent): Record<string, unknown> {
    try {
        const parsed = JSON.parse(event.data);
        return parsed && typeof parsed === 'object' ? parsed as Record<string, unknown> : {};
    } catch {
        return {};
    }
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
    const [agent, setAgent] = useState<AgentKey>('default');
    const [messages, setMessages] = useState<ChatMessage[]>([]);
    const [inputText, setInputText] = useState('');
    const [streaming, setStreaming] = useState(false);
    const [error, setError] = useState<string | null>(null);

    const streamingContentRef = useRef('');
    const eventSourceRef = useRef<EventSource | null>(null);
    const messagesEndRef = useRef<HTMLDivElement>(null);
    const inputRef = useRef<HTMLInputElement>(null);

    // biome-ignore lint/correctness/useExhaustiveDependencies: dependency signals intent to scroll on message changes
    useEffect(() => {
        messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
    }, [messages]);

    useEffect(() => {
        inputRef.current?.focus();
    }, []);

    const closeStream = useCallback(() => {
        if (eventSourceRef.current) {
            eventSourceRef.current.close();
            eventSourceRef.current = null;
        }
    }, []);

    useEffect(() => {
        return () => closeStream();
    }, [closeStream]);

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

    const finalizeStreamingMessage = useCallback((content: string, agentKey: AgentKey) => {
        if (!content) return;
        setMessages((prev) => {
            const copy = [...prev];
            const lastIdx = copy.length - 1;
            if (lastIdx >= 0 && copy[lastIdx].id === '__streaming__') {
                copy[lastIdx] = {
                    ...copy[lastIdx],
                    id: nextMsgId(),
                    content,
                };
                return copy;
            }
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
        (query: string, agentKey: AgentKey) => {
            closeStream();
            setError(null);

            streamingContentRef.current = '';

            const es = new EventSource(streamUrl(query, agentKey));
            eventSourceRef.current = es;

            es.addEventListener('token', (event: MessageEvent) => {
                const payload = parseSsePayload(event);
                const token = payload.token;
                if (typeof token !== 'string') return;
                streamingContentRef.current += token;
                upsertStreamingMessage(streamingContentRef.current, agentKey);
            });

            es.addEventListener('complete', (event: MessageEvent) => {
                const payload = parseSsePayload(event);
                const answer = typeof payload.answer === 'string' ? payload.answer : streamingContentRef.current;
                finalizeStreamingMessage(answer, agentKey);
                streamingContentRef.current = '';
                setStreaming(false);
                es.close();
                eventSourceRef.current = null;
            });

            es.onerror = () => {
                const partial = streamingContentRef.current;
                if (partial) {
                    finalizeStreamingMessage(partial, agentKey);
                }
                streamingContentRef.current = '';
                setStreaming(false);
                setError(partial
                    ? 'Streaming stopped before completion. Partial response was preserved.'
                    : 'SSE connection failed. The chat backend may be unavailable.');
                es.close();
                eventSourceRef.current = null;
            };
        },
        [closeStream, finalizeStreamingMessage, upsertStreamingMessage],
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

        startSSEStream(trimmed, agent);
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
        </div>
    );
}
