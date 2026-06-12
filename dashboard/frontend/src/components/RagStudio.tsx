import { useCallback, useEffect, useRef, useState } from 'react';
import { V1_BASE } from '../hooks/apiUtils';
import type { RetrievalResponse, SearchResult } from '../hooks/useApi';
import { useRetrieval, fetchApi } from '../hooks/useApi';
import { formatScore } from '../utils/formatScore';

const emptyChannels = { semantic: 0, lexical: 0, graph: 0 };

function streamUrl(queryText: string): string {
    const base = new URL(`${V1_BASE}/query/stream`, window.location.origin);
    base.searchParams.set('query', queryText);
    return V1_BASE.startsWith('/') ? `${base.pathname}${base.search}` : base.toString();
}

function isRecord(value: unknown): value is Record<string, unknown> {
    return value !== null && typeof value === 'object';
}

function numericField(value: unknown): number {
    return typeof value === 'number' ? value : 0;
}

function optionalNumericField(value: unknown): number | undefined {
    return typeof value === 'number' ? value : undefined;
}

function normalizeSearchResult(value: unknown): SearchResult | null {
    if (!isRecord(value)) return null;
    const scores = isRecord(value.scores) ? value.scores : value;
    const chunkId = value.chunk_id;
    const documentId = value.document_id;
    const text = value.text;
    if (typeof chunkId !== 'string' || typeof documentId !== 'string' || typeof text !== 'string') {
        return null;
    }
    return {
        chunk_id: chunkId,
        document_id: documentId,
        text,
        parent_text: typeof value.parent_text === 'string' ? value.parent_text : undefined,
        lexical_score: numericField(scores.lexical ?? value.lexical_score),
        semantic_score: numericField(scores.semantic ?? value.semantic_score),
        graph_score: numericField(scores.graph ?? value.graph_score),
        rrf_score: numericField(scores.rrf ?? value.rrf_score),
        rerank_score: optionalNumericField(scores.rerank ?? value.rerank_score),
        final_score: numericField(scores.final ?? value.final_score),
        metadata: isRecord(value.metadata) ? value.metadata : {},
    };
}

function normalizeSearchResults(value: unknown): SearchResult[] {
    if (!Array.isArray(value)) return [];
    return value.map(normalizeSearchResult).filter((result): result is SearchResult => result !== null);
}

function parseSsePayload(event: MessageEvent): Record<string, unknown> {
    try {
        const parsed = JSON.parse(event.data);
        return parsed && typeof parsed === 'object' ? parsed : {};
    } catch {
        return {};
    }
}

export function RagStudio() {
    const [query, setQuery] = useState('');
    const [streaming, setStreaming] = useState(false);
    const [streamedAnswer, setStreamedAnswer] = useState('');
    const [streamError, setStreamError] = useState<string | null>(null);
    const [streamedData, setStreamedData] = useState<RetrievalResponse | null>(null);
    const [streamingEnabled, setStreamingEnabled] = useState(true);
    const eventSourceRef = useRef<EventSource | null>(null);
    const { data, loading, error } = useRetrieval();

    useEffect(() => {
        fetchApi<{ config: Record<string, { value: unknown }> }>('/config')
            .then(data => {
                const cfg = data?.config;
                if (cfg && 'rag_answer_streaming_enabled' in cfg) {
                    setStreamingEnabled(cfg['rag_answer_streaming_enabled'].value === true);
                }
            })
            .catch(() => {
                setStreamingEnabled(true);
            });
    }, []);

    useEffect(() => () => eventSourceRef.current?.close(), []);

    const fallbackToRetrieval = useCallback(
        async (queryText: string, message?: string) => {
            setStreaming(false);
            setStreamError(message ?? null);
            try {
                const result = await fetchApi<RetrievalResponse>('/v1/query', {
                    method: 'POST',
                    body: JSON.stringify({ query: queryText }),
                });
                if (result) {
                    if (result.answer) {
                        setStreamedAnswer(result.answer);
                    }
                    setStreamedData(result);
                }
            } catch (err) {
                setStreamError(err instanceof Error ? err.message : 'Fallback query failed');
            }
        },
        []
    );

    const handleSubmit = useCallback(
        async (event: React.FormEvent) => {
            event.preventDefault();
            const queryText = query.trim();
            if (!queryText) return;

            eventSourceRef.current?.close();
            setStreamedAnswer('');
            setStreamError(null);
            setStreamedData(null);

            if (!streamingEnabled) {
                setStreaming(false);
                try {
                    const result = await fetchApi<RetrievalResponse & { answer?: string }>(
                        '/v1/query',
                        {
                            method: 'POST',
                            body: JSON.stringify({ query: queryText }),
                        }
                    );
                    if (result) {
                        if (result.answer) {
                            setStreamedAnswer(result.answer);
                        }
                        setStreamedData(result);
                    }
                } catch (err) {
                    setStreamError(err instanceof Error ? err.message : 'Query failed');
                }
                return;
            }

            setStreaming(true);
            let receivedToken = false;
            let completed = false;
            const source = new EventSource(streamUrl(queryText));
            eventSourceRef.current = source;

            source.addEventListener('token', event => {
                const payload = parseSsePayload(event);
                const token = payload.token;
                if (typeof token !== 'string') return;
                receivedToken = true;
                setStreamedAnswer(previous => `${previous}${token}`);
            });

            source.addEventListener('complete', event => {
                completed = true;
                source.close();
                eventSourceRef.current = null;
                setStreaming(false);

                const payload = parseSsePayload(event);
                const answer = payload.answer;
                if (typeof answer === 'string' && answer) {
                    setStreamedAnswer(answer);
                }
                setStreamedData({
                    query: typeof payload.query === 'string' ? payload.query : queryText,
                    results: normalizeSearchResults(payload.results),
                    total_results: typeof payload.total_results === 'number' ? payload.total_results : 0,
                    channels: payload.channels && typeof payload.channels === 'object'
                        ? payload.channels as RetrievalResponse['channels']
                        : emptyChannels,
                    generation_status: typeof payload.generation_status === 'string' ? payload.generation_status : undefined,
                    answer_status: typeof payload.answer_status === 'string' ? payload.answer_status : undefined,
                    verification_status: typeof payload.verification_status === 'string' ? payload.verification_status : undefined,
                });
            });

            source.addEventListener('error', event => {
                const payload = 'data' in event ? parseSsePayload(event as MessageEvent) : {};
                const reason = typeof payload.reason === 'string' ? payload.reason : null;
                source.close();
                eventSourceRef.current = null;
                setStreaming(false);
                if (!completed && !receivedToken) {
                    void fallbackToRetrieval(queryText, reason ? `Streaming unavailable: ${reason}` : undefined);
                    return;
                }
                if (!completed) {
                    setStreamError(reason ? `Streaming stopped: ${reason}` : 'Streaming stopped before completion');
                }
            });
        },
        [fallbackToRetrieval, query]
    );

    const displayData = streamedData ?? data;
    const results: SearchResult[] = displayData?.results ?? [];
    const busy = loading || streaming;

    return (
        <div className="animate-fadeIn">
            <div className="page-header">
                <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-3)' }}>
                    <h2>RAG Studio</h2>
                    <span className={`badge ${streamingEnabled ? 'badge-success' : 'badge-warning'}`}>
                        Streaming: {streamingEnabled ? 'ON' : 'OFF'}
                    </span>
                </div>
                <p>Advanced RAG pipeline{streamingEnabled ? ' with real-time streaming' : ''}</p>
            </div>

            <form onSubmit={handleSubmit}>
                <div className="query-input-container">
                    <input
                        type="text"
                        className="form-input query-input"
                        placeholder="Enter your query..."
                        value={query}
                        onChange={event => setQuery(event.target.value)}
                    />
                    <button type="submit" className="btn btn-primary" disabled={busy || !query.trim()}>
                        {busy ? (
                            <>
                                <span className="spinner" style={{ width: 16, height: 16 }} />
                                {streaming ? 'Streaming...' : 'Searching...'}
                            </>
                        ) : (
                            <>
                                <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                                    <title>Search</title>
                                    <circle cx="11" cy="11" r="8" />
                                    <line x1="21" y1="21" x2="16.65" y2="16.65" />
                                </svg>
                                Search
                            </>
                        )}
                    </button>
                </div>
            </form>

            {(error || streamError) && (
                <div style={{
                    background: 'rgba(239, 68, 68, 0.1)',
                    padding: 'var(--space-4)',
                    borderRadius: 'var(--radius-lg)',
                    color: 'var(--color-error)',
                    marginBottom: 'var(--space-6)',
                }}>
                    Error: {error || streamError}
                </div>
            )}

            {(streamedAnswer || streaming) && (
                <div className="card" style={{ marginBottom: 'var(--space-6)' }}>
                    <div className="card-header">
                        <div>
                            <h3>Streaming Answer</h3>
                            <p style={{ fontSize: 'var(--text-sm)' }}>
                                {streaming ? 'Answer tokens are arriving live.' : 'Streaming answer complete.'}
                            </p>
                        </div>
                        <span className={`badge ${streaming ? 'badge-info' : 'badge-success'}`}>
                            {streaming ? 'Streaming' : 'Complete'}
                        </span>
                    </div>
                    <div className="result-text" aria-live="polite">
                        {streamedAnswer || 'Waiting for the first token...'}
                    </div>
                </div>
            )}

            {displayData && displayData.generation_status === 'not_run' && (
                <div className="card" style={{ marginBottom: 'var(--space-6)' }}>
                    <div className="card-header">
                        <div>
                            <h3>Answer Generation</h3>
                            <p style={{ fontSize: 'var(--text-sm)' }}>
                                Answer generation was not run
                                {displayData.answer_status === 'retrieval_only'
                                    ? ' (no LLM provider configured)'
                                    : ''}.
                                Showing retrieval results only.
                            </p>
                        </div>
                        <span className="badge badge-warning">Generation not run</span>
                    </div>
                </div>
            )}

            {displayData && displayData.generation_status !== 'not_run' && displayData.generation_status != null && (
                <div className="card" style={{ marginBottom: 'var(--space-6)' }}>
                    <div className="card-header">
                        <div>
                            <h3>Answer Generation</h3>
                            <p style={{ fontSize: 'var(--text-sm)' }}>
                                {displayData.answer_status === 'generated'
                                    ? 'A generated answer was produced.'
                                    : displayData.verification_status === 'verified'
                                    ? 'Answer was verified.'
                                    : `Status: ${displayData.answer_status ?? displayData.generation_status}`}
                            </p>
                        </div>
                        <span className={`badge ${displayData.answer_status === 'generated' ? 'badge-success' : 'badge-info'}`}>
                            {displayData.generation_status === 'generated' ? 'Generated' : displayData.generation_status}
                        </span>
                    </div>
                </div>
            )}

            {displayData && (
                <div>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 'var(--space-4)' }}>
                        <h3>Results ({displayData.total_results})</h3>
                        {displayData.query_plan != null && (
                            <span className="badge badge-info">Query Plan Available</span>
                        )}
                    </div>

                    {results.length === 0 ? (
                        <div className="empty-state">
                            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                                <title>No results</title>
                                <circle cx="11" cy="11" r="8" />
                                <line x1="21" y1="21" x2="16.65" y2="16.65" />
                            </svg>
                            <p>No results found for your query.</p>
                        </div>
                    ) : (
                        <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-4)' }}>
                            {results.map((result, index) => (
                                <div key={result.chunk_id} className="result-card">
                                    <div className="result-header">
                                        <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-3)' }}>
                                            <span style={{
                                                width: 28,
                                                height: 28,
                                                background: 'var(--color-accent-gradient)',
                                                borderRadius: 'var(--radius-full)',
                                                display: 'flex',
                                                alignItems: 'center',
                                                justifyContent: 'center',
                                                fontSize: 'var(--text-sm)',
                                                fontWeight: 600,
                                                color: 'white',
                                            }}>
                                                {index + 1}
                                            </span>
                                            <span style={{ fontSize: 'var(--text-sm)', color: 'var(--color-text-tertiary)' }}>
                                                Doc: {result.document_id.slice(0, 8)}...
                                            </span>
                                        </div>
                                        <div className="result-scores">
                                            <div className="result-score">
                                                <span className="result-score-label">Final</span>
                                                <span className="result-score-value" style={{ color: 'var(--color-success)' }}>
                                                    {formatScore(result.final_score)}
                                                </span>
                                            </div>
                                            <div className="result-score">
                                                <span className="result-score-label">RRF</span>
                                                <span className="result-score-value">{formatScore(result.rrf_score)}</span>
                                            </div>
                                            <div className="result-score">
                                                <span className="result-score-label">Lexical</span>
                                                <span className="result-score-value">{formatScore(result.lexical_score)}</span>
                                            </div>
                                            <div className="result-score">
                                                <span className="result-score-label">Semantic</span>
                                                <span className="result-score-value">{formatScore(result.semantic_score)}</span>
                                            </div>
                                            <div className="result-score">
                                                <span className="result-score-label">Graph</span>
                                                <span className="result-score-value">{formatScore(result.graph_score)}</span>
                                            </div>
                                            <div className="result-score">
                                                <span className="result-score-label">Rerank</span>
                                                <span className="result-score-value">{formatScore(result.rerank_score)}</span>
                                            </div>
                                        </div>
                                    </div>
                                    <div className="result-text">{result.text}</div>
                                    {result.parent_text && result.parent_text !== result.text && (
                                        <details style={{ marginTop: 'var(--space-3)' }}>
                                            <summary style={{ cursor: 'pointer', fontSize: 'var(--text-sm)', color: 'var(--color-accent-primary)' }}>
                                                Show parent context
                                            </summary>
                                            <div style={{
                                                marginTop: 'var(--space-2)',
                                                padding: 'var(--space-3)',
                                                background: 'var(--color-bg-secondary)',
                                                borderRadius: 'var(--radius-md)',
                                                fontSize: 'var(--text-sm)',
                                                color: 'var(--color-text-tertiary)',
                                                whiteSpace: 'pre-wrap',
                                            }}>
                                                {result.parent_text}
                                            </div>
                                        </details>
                                    )}
                                </div>
                            ))}
                        </div>
                    )}
                </div>
            )}

            {!displayData && !busy && (
                <div className="empty-state">
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                        <title>Query prompt</title>
                        <circle cx="11" cy="11" r="8" />
                        <line x1="21" y1="21" x2="16.65" y2="16.65" />
                    </svg>
                    <p>Enter a query to search your documents</p>
                </div>
            )}
        </div>
    );
}
