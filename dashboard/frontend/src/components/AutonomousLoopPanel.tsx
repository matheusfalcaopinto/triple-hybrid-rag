import { useEffect, useMemo, useState } from 'react';
import { useTenant } from '../context/useTenant';
import { useAgentBudget, useHumanReviews, useOrchestrationLoop } from '../hooks/useApi';
import type { AgentBudgetResponse, HumanReviewDecisionPayload, HumanReviewProposal, OrchestrationLoopResponse } from '../hooks/useApi';

function nextLoopJobId(): string {
    return `loop-ui-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;
}

function nextDecisionKey(reviewId: string, decision: string): string {
    return `human-review-ui-${reviewId}-${decision}`.replace(/[^A-Za-z0-9_.:-]/g, '-').slice(0, 120);
}

export function AutonomousLoopPanel() {
    const { tenantId } = useTenant();
    return <AutonomousLoopPanelBody key={tenantId} />;
}

function statusBadge(status: string | undefined): string {
    if (status === 'completed' || status === 'approved' || status === 'applied') return 'badge-success';
    if (status === 'failed' || status === 'cancelled' || status === 'rejected') return 'badge-error';
    if (status === 'running' || status === 'processing' || status === 'pending') return 'badge-warning';
    return 'badge-info';
}

function parseObjectives(raw: string): string[] {
    return raw
        .split('\n')
        .map((item) => item.trim())
        .filter(Boolean);
}

function resultLabel(result: Record<string, unknown>, index: number): string {
    for (const key of ['summary', 'answer', 'output', 'content', 'message', 'objective']) {
        const value = result[key];
        if (typeof value === 'string' && value.trim()) return value;
    }
    for (const key of ['plan', 'item']) {
        const value = result[key];
        if (value && typeof value === 'object' && !Array.isArray(value)) {
            const objective = (value as Record<string, unknown>).objective;
            if (typeof objective === 'string' && objective.trim()) return objective;
        }
    }
    return `Loop iteration ${index + 1}`;
}

function queueLabel(item: Record<string, unknown>, index: number): string {
    for (const key of ['objective', 'task', 'query', 'content']) {
        const value = item[key];
        if (typeof value === 'string' && value.trim()) return value;
    }
    return `Queued item ${index + 1}`;
}

function prettyJson(value: unknown): string {
    if (value === undefined || value === null) return '{}';
    return JSON.stringify(value, null, 2);
}

function reviewStatusLabel(status: string): string {
    if (status === 'approved') return 'approved (ready to apply)';
    if (status === 'applied') return 'applied';
    if (status === 'rejected') return 'rejected';
    return status;
}

function AutonomousLoopPanelBody() {
    const { loading, error, submitLoop, getLoopJob, resumeLoopJob, stopLoopJob } = useOrchestrationLoop();
    const [objectivesText, setObjectivesText] = useState('Inspect the tenant corpus for unresolved evidence gaps.\nPropose the next safe retrieval action.');
    const [collection, setCollection] = useState('general');
    const [maxIterations, setMaxIterations] = useState(2);
    const [requireHumanReview, setRequireHumanReview] = useState(false);
    const [jobId, setJobId] = useState('');
    const [idempotencyKey, setIdempotencyKey] = useState('');
    const [response, setResponse] = useState<OrchestrationLoopResponse | null>(null);
    const [message, setMessage] = useState<string | null>(null);
    const [messageKind, setMessageKind] = useState<'success' | 'error'>('success');

    const objectives = useMemo(() => parseObjectives(objectivesText), [objectivesText]);

    const showMessage = (text: string, kind: 'success' | 'error' = 'success') => {
        setMessage(text);
        setMessageKind(kind);
    };

    const applyResponse = (result: OrchestrationLoopResponse, prefix = 'Loop job') => {
        setResponse(result);
        setJobId(result.job.job_id);
        showMessage(`${prefix} ${result.job.job_id} ${result.job.status}`);
    };

    const submit = async () => {
        if (objectives.length === 0) {
            showMessage('At least one objective is required.', 'error');
            return;
        }
        const boundedIterations = Math.max(1, Math.min(50, Math.trunc(maxIterations || 1)));
        const explicitJobId = jobId.trim() || nextLoopJobId();
        setJobId(explicitJobId);
        setMessage(null);
        setResponse(null);
        const result = await submitLoop({
            objectives,
            collection: collection.trim() || 'general',
            job_id: explicitJobId,
            ...(idempotencyKey.trim() ? { idempotency_key: idempotencyKey.trim() } : {}),
            max_iterations: boundedIterations,
            metadata: {
                surface: 'dashboard_chat_loop',
                require_human_review: requireHumanReview,
            },
        });
        if (result) {
            applyResponse(result);
            return;
        }
        const recovered = await getLoopJob(explicitJobId, { recoverSubmission: true });
        if (recovered) {
            applyResponse(recovered, 'Recovered loop job');
        }
    };

    const checkStatus = async () => {
        if (!jobId.trim()) {
            showMessage('Loop job id is required to check status.', 'error');
            return;
        }
        setMessage(null);
        const result = await getLoopJob(jobId.trim());
        if (result) applyResponse(result);
    };

    const resume = async () => {
        if (!jobId.trim()) {
            showMessage('Loop job id is required to resume.', 'error');
            return;
        }
        setMessage(null);
        const result = await resumeLoopJob(jobId.trim());
        if (result) applyResponse(result);
    };

    const stop = async () => {
        if (!jobId.trim()) {
            showMessage('Loop job id is required to stop.', 'error');
            return;
        }
        setMessage(null);
        const result = await stopLoopJob(jobId.trim());
        if (result) applyResponse(result);
    };

    const alertText = error || message;
    const alertKind = error || messageKind === 'error' ? 'config-alert-error' : 'config-alert-success';
    const results = response?.result.results ?? [];
    const queue = response?.result.queue ?? [];
    const status = response?.result.status ?? {};

    return (
        <section className="card" style={{ marginTop: 'var(--space-6)' }}>
            <div className="card-header">
                <div>
                    <h3>Autonomous Loop</h3>
                    <p style={{ fontSize: 'var(--text-sm)' }}>Run, recover, resume, or stop the tenant-scoped orchestration loop through /v1/agents/loop.</p>
                </div>
                {response && <span className={`badge ${statusBadge(response.job.status)}`}>{response.job.status}</span>}
            </div>

            {alertText && <div className={`config-alert ${alertKind}`}>{alertText}</div>}

            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 'var(--space-4)' }}>
                <div className="form-group">
                    <label className="form-label" htmlFor="loop-collection">Loop Collection</label>
                    <input id="loop-collection" className="form-input" value={collection} onChange={(event) => setCollection(event.target.value)} />
                </div>
                <div className="form-group">
                    <label className="form-label" htmlFor="loop-max-iterations">Loop Max Iterations</label>
                    <input id="loop-max-iterations" className="form-input" type="number" min={1} max={50} value={maxIterations} onChange={(event) => setMaxIterations(Number(event.target.value))} />
                </div>
                <div className="form-group">
                    <label className="form-label" htmlFor="loop-job-id">Loop Job ID</label>
                    <div style={{ display: 'flex', gap: 'var(--space-2)' }}>
                        <input id="loop-job-id" className="form-input" value={jobId} onChange={(event) => setJobId(event.target.value)} placeholder="Generated before submit" />
                        <button type="button" className="btn btn-secondary" onClick={() => setJobId(nextLoopJobId())} disabled={loading}>Generate</button>
                    </div>
                </div>
                <div className="form-group">
                    <label className="form-label" htmlFor="loop-idempotency">Loop Idempotency Key</label>
                    <input id="loop-idempotency" className="form-input" value={idempotencyKey} onChange={(event) => setIdempotencyKey(event.target.value)} placeholder="Optional stable key" />
                </div>
            </div>

            <div className="form-group">
                <label className="form-label" htmlFor="loop-objectives">Loop Objectives</label>
                <textarea id="loop-objectives" className="form-input" rows={4} value={objectivesText} onChange={(event) => setObjectivesText(event.target.value)} />
                <p style={{ fontSize: 'var(--text-xs)', color: 'var(--color-text-tertiary)', marginTop: 'var(--space-1)' }}>One objective per line. {objectives.length} objective(s) ready.</p>
            </div>

            <label className="form-checkbox" style={{ marginBottom: 'var(--space-4)' }}>
                <input type="checkbox" checked={requireHumanReview} onChange={(event) => setRequireHumanReview(event.target.checked)} />
                Require human review before applying loop effects
            </label>

            <div style={{ display: 'flex', gap: 'var(--space-3)', flexWrap: 'wrap' }}>
                <button type="button" className="btn btn-primary" onClick={submit} disabled={loading || objectives.length === 0}>Submit Loop</button>
                <button type="button" className="btn btn-secondary" onClick={checkStatus} disabled={loading}>Check Loop Status</button>
                <button type="button" className="btn btn-secondary" onClick={resume} disabled={loading}>Resume Loop</button>
                <button type="button" className="btn btn-secondary" onClick={stop} disabled={loading}>Stop Loop</button>
            </div>

            {response && (
                <div style={{ marginTop: 'var(--space-5)' }}>
                    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: 'var(--space-3)', marginBottom: 'var(--space-4)' }}>
                        <span className="form-input" aria-label="Loop job id">{response.job.job_id}</span>
                        <span className="form-input" aria-label="Loop tenant">{response.tenant_id}</span>
                        <span className="form-input" aria-label="Loop checkpoint count">{response.metadata.checkpoint_count ?? results.length} checkpoint(s)</span>
                        <span className="form-input" aria-label="Loop iterations">{response.job.completed_steps.length}/{response.metadata.max_iterations ?? maxIterations} iteration(s)</span>
                    </div>
                    {response.error && <div className="config-alert config-alert-error">{response.error}</div>}
                    {Object.keys(status).length > 0 && (
                        <article className="config-item-card">
                            <div className="config-item-header">
                                <span className="config-item-label">Loop Status</span>
                                <span className="badge badge-info">status</span>
                            </div>
                            <pre style={{ whiteSpace: 'pre-wrap', margin: 0 }}>{prettyJson(status)}</pre>
                        </article>
                    )}
                    {queue.length > 0 && (
                        <div style={{ marginTop: 'var(--space-4)' }}>
                            <h4>Initial Queue</h4>
                            {queue.map((item, index) => (
                                <article key={`loop-queue-${index}`} className="config-item-card">
                                    <p>{queueLabel(item, index)}</p>
                                </article>
                            ))}
                        </div>
                    )}
                    {results.length > 0 && (
                        <div style={{ marginTop: 'var(--space-4)' }}>
                            <h4>Loop Results</h4>
                            {results.map((item, index) => (
                                <article key={`loop-result-${index}`} className="config-item-card">
                                    <div className="config-item-header">
                                        <span className="config-item-label">Iteration {index + 1}</span>
                                        <span className="badge badge-info">checkpoint</span>
                                    </div>
                                    <p style={{ whiteSpace: 'pre-wrap' }}>{resultLabel(item, index)}</p>
                                </article>
                            ))}
                        </div>
                    )}
                </div>
            )}

            <HumanReviewPanel jobId={jobId.trim()} />
            <AgentBudgetPanel defaultSessionId={jobId.trim()} />
        </section>
    );
}

function HumanReviewPanel({ jobId }: { jobId: string }) {
    const { loading, error, listHumanReviews, getHumanReview, decideHumanReview } = useHumanReviews();
    const [reviews, setReviews] = useState<HumanReviewProposal[]>([]);
    const [selectedReview, setSelectedReview] = useState<HumanReviewProposal | null>(null);
    const [reason, setReason] = useState('Reviewed evidence and configuration hash from dashboard.');
    const [includeJobFilter, setIncludeJobFilter] = useState(true);
    const [message, setMessage] = useState<string | null>(null);
    const [messageKind, setMessageKind] = useState<'success' | 'error'>('success');

    const loadReviews = async () => {
        setMessage(null);
        const result = await listHumanReviews({
            status_filter: 'pending',
            ...(includeJobFilter && jobId ? { job_id: jobId } : {}),
        });
        if (result) {
            setReviews(result);
            setSelectedReview(result[0] ?? null);
            setMessage(`Loaded ${result.length} pending human review(s).`);
            setMessageKind('success');
        }
    };

    const loadDetail = async (reviewId: string) => {
        setMessage(null);
        const result = await getHumanReview(reviewId);
        if (result) {
            setSelectedReview(result);
            setMessage(`Loaded human review ${reviewId}.`);
            setMessageKind('success');
        }
    };

    const decide = async (decision: HumanReviewDecisionPayload['decision']) => {
        if (!selectedReview) return;
        if (!reason.trim()) {
            setMessage('Decision reason is required.');
            setMessageKind('error');
            return;
        }
        setMessage(null);
        const result = await decideHumanReview(selectedReview.review_id, {
            decision,
            reason: reason.trim(),
            expected_status: 'pending',
            idempotency_key: nextDecisionKey(selectedReview.review_id, decision),
        });
        if (result) {
            setSelectedReview(result);
            setReviews((current) => current.map((item) => (item.review_id === result.review_id ? result : item)));
            setMessage(`Human review ${result.review_id} ${reviewStatusLabel(result.status)}.`);
            setMessageKind('success');
        }
    };

    const alertText = error || message;
    const alertKind = error || messageKind === 'error' ? 'config-alert-error' : 'config-alert-success';

    return (
        <article className="config-item-card" style={{ marginTop: 'var(--space-5)' }}>
            <div className="config-item-header">
                <span className="config-item-label">Human Review Gate</span>
                <span className="badge badge-info">ID72</span>
            </div>
            <p style={{ fontSize: 'var(--text-sm)' }}>List pending server-authorized reviews, inspect the exact proposed action, evidence, and hashes, then approve or reject with compare-and-set status.</p>
            {alertText && <div className={`config-alert ${alertKind}`}>{alertText}</div>}
            <label className="form-checkbox" style={{ margin: 'var(--space-3) 0' }}>
                <input type="checkbox" checked={includeJobFilter} onChange={(event) => setIncludeJobFilter(event.target.checked)} />
                Filter by current job when available
            </label>
            <div style={{ display: 'flex', gap: 'var(--space-3)', flexWrap: 'wrap' }}>
                <button type="button" className="btn btn-secondary" onClick={loadReviews} disabled={loading}>Load Human Reviews</button>
                {selectedReview && <button type="button" className="btn btn-secondary" onClick={() => loadDetail(selectedReview.review_id)} disabled={loading}>Refresh Review Detail</button>}
            </div>
            {reviews.length > 0 && (
                <div style={{ marginTop: 'var(--space-4)' }}>
                    <h4>Pending Reviews</h4>
                    {reviews.map((review) => (
                        <button key={review.review_id} type="button" className="config-item-card" onClick={() => setSelectedReview(review)} style={{ textAlign: 'left', width: '100%', marginBottom: 'var(--space-2)' }}>
                            <div className="config-item-header">
                                <span className="config-item-label">{review.review_id}</span>
                                <span className={`badge ${statusBadge(review.status)}`}>{reviewStatusLabel(review.status)}</span>
                            </div>
                            <p style={{ margin: 0 }}>{review.workflow_name ?? 'workflow'} · {review.step ?? 'step'} · job {review.job_id ?? 'unknown'}</p>
                        </button>
                    ))}
                </div>
            )}
            {selectedReview && (
                <div style={{ marginTop: 'var(--space-4)' }}>
                    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: 'var(--space-3)', marginBottom: 'var(--space-4)' }}>
                        <span className="form-input" aria-label="Human review id">{selectedReview.review_id}</span>
                        <span className="form-input" aria-label="Human review status">{reviewStatusLabel(selectedReview.status)}</span>
                        <span className="form-input" aria-label="Human review action hash">action {selectedReview.action_hash ?? 'missing'}</span>
                        <span className="form-input" aria-label="Human review config hash">config {selectedReview.config_hash ?? 'missing'}</span>
                    </div>
                    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: 'var(--space-3)' }}>
                        <article className="config-item-card">
                            <div className="config-item-header"><span className="config-item-label">Proposed Payload</span></div>
                            <pre style={{ whiteSpace: 'pre-wrap', margin: 0 }}>{prettyJson(selectedReview.action)}</pre>
                        </article>
                        <article className="config-item-card">
                            <div className="config-item-header"><span className="config-item-label">Review Evidence</span></div>
                            <pre style={{ whiteSpace: 'pre-wrap', margin: 0 }}>{prettyJson(selectedReview.evidence)}</pre>
                        </article>
                        <article className="config-item-card">
                            <div className="config-item-header"><span className="config-item-label">Review Config</span></div>
                            <pre style={{ whiteSpace: 'pre-wrap', margin: 0 }}>{prettyJson(selectedReview.config)}</pre>
                        </article>
                    </div>
                    {selectedReview.reason && <p style={{ marginTop: 'var(--space-3)' }}>Decision reason: {selectedReview.reason}</p>}
                    <div className="form-group" style={{ marginTop: 'var(--space-4)' }}>
                        <label className="form-label" htmlFor="human-review-reason">Human Review Decision Reason</label>
                        <textarea id="human-review-reason" className="form-input" rows={3} value={reason} onChange={(event) => setReason(event.target.value)} />
                    </div>
                    <div style={{ display: 'flex', gap: 'var(--space-3)', flexWrap: 'wrap' }}>
                        <button type="button" className="btn btn-primary" onClick={() => decide('approved')} disabled={loading || selectedReview.status !== 'pending'}>Approve Review</button>
                        <button type="button" className="btn btn-secondary" onClick={() => decide('rejected')} disabled={loading || selectedReview.status !== 'pending'}>Reject Review</button>
                    </div>
                </div>
            )}
        </article>
    );
}

function isNoCurrentBudgetMessage(text: string | null): boolean {
    const normalized = (text ?? '').toLowerCase();
    return normalized.includes('current budget session has not been resolved') || normalized.includes('budget session has not been resolved') || normalized.includes('not found');
}

function AgentBudgetPanel({ defaultSessionId }: { defaultSessionId: string }) {
    const { loading, error, getCurrentBudgetSession, getBudgetSession, resetBudgetSession } = useAgentBudget();
    const [sessionId, setSessionId] = useState('');
    const [resetReason, setResetReason] = useState('Dashboard operator reset for rerun after review.');
    const [budget, setBudget] = useState<AgentBudgetResponse | null>(null);
    const [message, setMessage] = useState<string | null>(null);
    const [messageKind, setMessageKind] = useState<'success' | 'error' | 'info'>('info');
    const [showManualSession, setShowManualSession] = useState(false);

    const resolvedSessionId = () => sessionId.trim() || defaultSessionId.trim();

    const showMissingSession = () => {
        setMessage('Budget session id is required for manual lookup or reset. Use the opaque session id returned by the server.');
        setMessageKind('error');
    };

    const applyCurrentBudgetResult = (result: AgentBudgetResponse | null) => {
        if (result) {
            setBudget(result);
            setSessionId(result.session_id);
            setMessage(`Loaded current budget session ${result.session_id}.`);
            setMessageKind('success');
            return;
        }
        setBudget(null);
        setMessage('No active budget session resolved for this request. Budget controls are disabled until the server binds a session.');
        setMessageKind('info');
    };

    const loadCurrentBudget = async () => {
        setMessage(null);
        const result = await getCurrentBudgetSession();
        applyCurrentBudgetResult(result);
    };

    useEffect(() => {
        let cancelled = false;
        const loadInitialBudget = async () => {
            setMessage(null);
            const result = await getCurrentBudgetSession();
            if (cancelled) return;
            applyCurrentBudgetResult(result);
        };
        void loadInitialBudget();
        return () => {
            cancelled = true;
        };
    }, [getCurrentBudgetSession]);

    const loadManualBudget = async () => {
        const id = resolvedSessionId();
        if (!id) {
            showMissingSession();
            return;
        }
        setMessage(null);
        const result = await getBudgetSession(id);
        if (result) {
            setBudget(result);
            setSessionId(result.session_id);
            setMessage(`Loaded budget session ${result.session_id}.`);
            setMessageKind('success');
        }
    };

    const resetBudget = async () => {
        const id = resolvedSessionId();
        if (!id) {
            showMissingSession();
            return;
        }
        setMessage(null);
        const result = await resetBudgetSession(id, resetReason);
        if (result) {
            setBudget(result);
            setSessionId(result.session_id);
            setMessage(`Reset budget session ${result.session_id}.`);
            setMessageKind('success');
        }
    };

    const visibleError = error && !(messageKind === 'info' && isNoCurrentBudgetMessage(error)) ? error : null;
    const alertText = visibleError || message;
    const alertKind = visibleError || messageKind === 'error' ? 'config-alert-error' : 'config-alert-success';

    return (
        <article className="config-item-card" style={{ marginTop: 'var(--space-5)' }}>
            <div className="config-item-header">
                <span className="config-item-label">Agent Budget Session</span>
                <span className="badge badge-info">ID70</span>
            </div>
            <p style={{ fontSize: 'var(--text-sm)' }}>Read the current server-bound budget session automatically. Manual lookup remains available for opaque session ids returned by the backend.</p>
            {alertText && <div className={`config-alert ${alertKind}`}>{alertText}</div>}
            <div style={{ display: 'flex', gap: 'var(--space-3)', flexWrap: 'wrap', marginBottom: 'var(--space-3)' }}>
                <button type="button" className="btn btn-secondary" onClick={loadCurrentBudget} disabled={loading}>Reload Current Budget</button>
                <button type="button" className="btn btn-secondary" onClick={() => setShowManualSession((value) => !value)} disabled={loading}>{showManualSession ? 'Hide Manual Budget Session' : 'Show Manual Budget Session'}</button>
            </div>
            {showManualSession && (
                <>
                    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 'var(--space-4)' }}>
                        <div className="form-group">
                            <label className="form-label" htmlFor="budget-session-id">Manual Budget Session ID</label>
                            <input id="budget-session-id" className="form-input" value={sessionId} onChange={(event) => setSessionId(event.target.value)} placeholder={defaultSessionId || 'Opaque server session id'} />
                        </div>
                        <div className="form-group">
                            <label className="form-label" htmlFor="budget-reset-reason">Budget Reset Reason</label>
                            <input id="budget-reset-reason" className="form-input" value={resetReason} onChange={(event) => setResetReason(event.target.value)} />
                        </div>
                    </div>
                    <div style={{ display: 'flex', gap: 'var(--space-3)', flexWrap: 'wrap' }}>
                        <button type="button" className="btn btn-secondary" onClick={loadManualBudget} disabled={loading}>Load Manual Budget Status</button>
                        <button type="button" className="btn btn-secondary" onClick={resetBudget} disabled={loading}>Reset Budget Session</button>
                    </div>
                </>
            )}
            {budget && (
                <div style={{ marginTop: 'var(--space-4)' }}>
                    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: 'var(--space-3)', marginBottom: 'var(--space-4)' }}>
                        <span className="form-input" aria-label="Budget session id">{budget.session_id}</span>
                        <span className="form-input" aria-label="Budget session status">{budget.enabled ? 'enabled' : 'disabled'}</span>
                        <span className="form-input" aria-label="Budget remaining tokens">tokens {budget.remaining_tokens ?? 'unlimited'}</span>
                        <span className="form-input" aria-label="Budget remaining cost">cost {budget.remaining_cost ?? 'unlimited'}</span>
                        <span className="form-input" aria-label="Budget reservations">{budget.reservations.length} reservation(s)</span>
                    </div>
                    <pre style={{ whiteSpace: 'pre-wrap', margin: 0 }}>{prettyJson(budget)}</pre>
                </div>
            )}
        </article>
    );
}
