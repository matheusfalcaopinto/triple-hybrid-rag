import { useCallback, useEffect, useState } from 'react';
import type { ReviewQueueItem } from '../hooks/useApi';
import { useReviewQueue } from '../hooks/useApi';

function confidenceLabel(confidence: number): string {
    return `${Math.round(confidence * 100)}%`;
}

function routingExplanation(item: ReviewQueueItem): string {
    const routing = item.metadata.review_routing;
    if (routing && typeof routing === 'object' && 'explanation' in routing) {
        return String((routing as Record<string, unknown>).explanation);
    }
    return 'Awaiting reviewer decision';
}

export function ReviewQueue() {
    const { loading, error, getQueue, decide } = useReviewQueue();
    const [tenantId, setTenantId] = useState('default');
    const [subjectId, setSubjectId] = useState('dashboard-reviewer');
    const [items, setItems] = useState<ReviewQueueItem[]>([]);
    const [activeFactId, setActiveFactId] = useState<string | null>(null);
    const [reason, setReason] = useState('reviewed source evidence');
    const [message, setMessage] = useState<string | null>(null);

    const activeItem = items.find(item => item.fact_id === activeFactId) ?? items[0] ?? null;

    const loadQueue = useCallback(async () => {
        const response = await getQueue(tenantId, subjectId);
        if (!response) return;
        setItems(response.candidate_facts);
        setActiveFactId(current => response.candidate_facts.some(item => item.fact_id === current)
            ? current
            : response.candidate_facts[0]?.fact_id ?? null);
    }, [getQueue, subjectId, tenantId]);

    useEffect(() => {
        void Promise.resolve().then(loadQueue);
    }, [loadQueue]);

    const submitDecision = async (decision: 'approve' | 'reject') => {
        if (!activeItem) return;
        const response = await decide(tenantId, subjectId, activeItem.fact_id, decision, reason);
        if (!response) return;
        const decisionLabel = decision === 'approve' ? 'approved' : 'rejected';
        setMessage(`${response.candidate_fact.fact_id} ${decisionLabel} by ${subjectId}`);
        await loadQueue();
    };

    return (
        <div className="animate-fadeIn">
            <div className="page-header review-queue-header">
                <div>
                    <h2>Review Queue</h2>
                    <p>Human decisions for facts routed between the double-threshold confidence bands.</p>
                </div>
                <button type="button" className="btn btn-secondary" onClick={loadQueue} disabled={loading}>
                    Refresh
                </button>
            </div>

            <div className="card review-queue-controls">
                <label className="form-group">
                    <span className="form-label">Tenant</span>
                    <input className="form-input" value={tenantId} onChange={event => setTenantId(event.target.value)} />
                </label>
                <label className="form-group">
                    <span className="form-label">Reviewer Subject</span>
                    <input className="form-input" value={subjectId} onChange={event => setSubjectId(event.target.value)} />
                </label>
            </div>

            {(error || message) && (
                <div className={`config-alert ${error ? 'config-alert-error' : 'config-alert-success'}`}>
                    {error || message}
                </div>
            )}

            <div className="review-queue-layout">
                <section className="card review-queue-list" aria-label="Candidate facts awaiting review">
                    <div className="card-header">
                        <div>
                            <h3>Queued Facts</h3>
                            <p className="review-queue-muted">{items.length} item(s) awaiting review</p>
                        </div>
                        {loading && <span className="spinner review-queue-spinner" />}
                    </div>
                    {items.length === 0 ? (
                        <div className="empty-state">No review-required facts for this tenant.</div>
                    ) : (
                        <div className="review-queue-items">
                            {items.map(item => (
                                <button
                                    key={item.fact_id}
                                    type="button"
                                    className={`review-queue-item ${activeItem?.fact_id === item.fact_id ? 'active' : ''}`}
                                    onClick={() => setActiveFactId(item.fact_id)}
                                >
                                    <span className="review-queue-fact">{item.subject} {item.predicate} {item.object_value}</span>
                                    <span className="review-queue-meta">
                                        <span className="badge badge-warning">{item.status}</span>
                                        <span>{confidenceLabel(item.confidence)}</span>
                                    </span>
                                </button>
                            ))}
                        </div>
                    )}
                </section>

                <section className="card review-queue-detail" aria-label="Selected candidate details">
                    {!activeItem ? (
                        <div className="empty-state">Select a queued fact to inspect its evidence context.</div>
                    ) : (
                        <>
                            <div className="card-header">
                                <div>
                                    <h3>{activeItem.subject} {activeItem.predicate} {activeItem.object_value}</h3>
                                    <p className="review-queue-muted">{activeItem.fact_id}</p>
                                </div>
                                <span className="badge badge-info">{confidenceLabel(activeItem.confidence)}</span>
                            </div>

                            <div className="review-queue-detail-grid">
                                <div>
                                    <span className="review-queue-label">Document</span>
                                    <span>{activeItem.document_id}</span>
                                </div>
                                <div>
                                    <span className="review-queue-label">Routing</span>
                                    <span>{routingExplanation(activeItem)}</span>
                                </div>
                                <div>
                                    <span className="review-queue-label">Claims</span>
                                    <span>{activeItem.claim_ids.length ? activeItem.claim_ids.join(', ') : 'No linked claims'}</span>
                                </div>
                            </div>

                            <label className="form-group review-queue-reason">
                                <span className="form-label">Decision Reason</span>
                                <textarea className="form-input" value={reason} onChange={event => setReason(event.target.value)} />
                            </label>

                            <div className="review-queue-actions">
                                <button type="button" className="btn btn-primary" onClick={() => submitDecision('approve')} disabled={loading}>
                                    Approve
                                </button>
                                <button type="button" className="btn btn-secondary" onClick={() => submitDecision('reject')} disabled={loading}>
                                    Reject
                                </button>
                            </div>
                        </>
                    )}
                </section>
            </div>
        </div>
    );
}
