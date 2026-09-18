import { useEffect, useRef, useState } from 'react';
import { useTenant } from '../context/useTenant';
import { useAdversarialAgent } from '../hooks/useApi';
import type { AdversarialPhaseResult, AdversarialResponse } from '../hooks/useApi';

function nextAdversarialJobId(): string {
    return `adversarial-ui-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;
}

const PHASE_LABELS: Record<string, string> = {
    present: 'Present',
    challenge: 'Challenge',
    bridge: 'Bridge',
    synthesize: 'Synthesize',
};

function statusBadge(status: string | undefined): string {
    if (status === 'completed') return 'badge-success';
    if (status === 'failed') return 'badge-error';
    if (status === 'running' || status === 'processing') return 'badge-warning';
    return 'badge-info';
}

function phaseName(step: AdversarialPhaseResult, index: number): string {
    const phase = typeof step.phase === 'string' ? step.phase : undefined;
    return phase ? PHASE_LABELS[phase] || phase : `Phase ${index + 1}`;
}

function recordLabel(record: Record<string, unknown>, fallback: string): string {
    for (const key of ['claim', 'argument', 'content', 'text', 'message']) {
        const value = record[key];
        if (typeof value === 'string' && value.trim()) return value;
    }
    return fallback;
}

export function AdversarialPanel() {
    const { tenantId } = useTenant();
    return <AdversarialPanelBody key={tenantId} />;
}

function AdversarialPanelBody() {
    const { loading, error, submitAdversarial, getAdversarialJob, resumeAdversarial } = useAdversarialAgent();
    const requestSeq = useRef(0);
    const mounted = useRef(true);

    useEffect(() => {
        mounted.current = true;
        return () => {
            mounted.current = false;
            requestSeq.current += 1;
        };
    }, []);

    const nextRequest = () => {
        requestSeq.current += 1;
        return requestSeq.current;
    };

    const isCurrentRequest = (requestId: number) => mounted.current && requestSeq.current === requestId;
    const [query, setQuery] = useState('Find counterarguments for the current tenant answer.');
    const [collection, setCollection] = useState('general');
    const [jobId, setJobId] = useState('');
    const [idempotencyKey, setIdempotencyKey] = useState('');
    const [response, setResponse] = useState<AdversarialResponse | null>(null);
    const [message, setMessage] = useState<string | null>(null);
    const [messageKind, setMessageKind] = useState<'success' | 'error'>('success');

    const showMessage = (text: string, kind: 'success' | 'error' = 'success') => {
        setMessage(text);
        setMessageKind(kind);
    };

    const submit = async () => {
        if (!query.trim()) {
            showMessage('Query is required.', 'error');
            return;
        }
        const requestId = nextRequest();
        setMessage(null);
        setResponse(null);
        const hadExistingJobId = Boolean(jobId.trim());
        const resolvedJobId = jobId.trim() || nextAdversarialJobId();
        setJobId(resolvedJobId);
        const result = await submitAdversarial({
            query: query.trim(),
            collection: collection.trim() || 'general',
            job_id: resolvedJobId,
            ...(idempotencyKey.trim() ? { idempotency_key: idempotencyKey.trim() } : {}),
            metadata: { surface: 'dashboard_chat_adversarial' },
        });
        if (result && isCurrentRequest(requestId)) {
            setResponse(result);
            setJobId(result.job.job_id);
            showMessage(`Adversarial job ${result.job.job_id} ${result.job.status}`);
            return;
        }
        if (isCurrentRequest(requestId)) {
            const recovered = await getAdversarialJob(resolvedJobId);
            if (recovered && isCurrentRequest(requestId)) {
                setResponse(recovered);
                setJobId(recovered.job.job_id);
                const prefix = hadExistingJobId ? 'Recovered adversarial job' : 'Recovered generated adversarial job';
                showMessage(`${prefix} ${recovered.job.job_id} ${recovered.job.status} after submit response was unavailable.`);
            }
        }
    };

    const checkStatus = async () => {
        if (!jobId.trim()) {
            showMessage('Job id is required to check status.', 'error');
            return;
        }
        const requestId = nextRequest();
        setMessage(null);
        const result = await getAdversarialJob(jobId.trim());
        if (result && isCurrentRequest(requestId)) {
            setResponse(result);
            showMessage(`Adversarial job ${result.job.job_id} ${result.job.status}`);
        }
    };

    const resume = async () => {
        if (!jobId.trim()) {
            showMessage('Job id is required to resume.', 'error');
            return;
        }
        const requestId = nextRequest();
        setMessage(null);
        const result = await resumeAdversarial(jobId.trim());
        if (result && isCurrentRequest(requestId)) {
            setResponse(result);
            showMessage(`Adversarial job ${result.job.job_id} ${result.job.status}`);
        }
    };

    const alertText = error || message;
    const alertKind = error || messageKind === 'error' ? 'config-alert-error' : 'config-alert-success';
    const steps = response?.result.steps ?? [];
    const counterarguments = response?.result.counterarguments ?? [];

    return (
        <section className="card" style={{ marginTop: 'var(--space-6)' }}>
            <div className="card-header">
                <div>
                    <h3>Adversarial Synthesis</h3>
                    <p style={{ fontSize: 'var(--text-sm)' }}>Run the four-phase present/challenge/bridge/synthesize flow and resume durable failures by job id.</p>
                </div>
                {response && <span className={`badge ${statusBadge(response.job.status)}`}>{response.job.status}</span>}
            </div>

            {alertText && <div className={`config-alert ${alertKind}`}>{alertText}</div>}

            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 'var(--space-4)' }}>
                <div className="form-group">
                    <label className="form-label" htmlFor="adversarial-collection">Collection</label>
                    <input id="adversarial-collection" className="form-input" value={collection} onChange={(event) => setCollection(event.target.value)} />
                </div>
                <div className="form-group">
                    <label className="form-label" htmlFor="adversarial-job-id">Adversarial Job ID</label>
                    <input id="adversarial-job-id" className="form-input" placeholder="Optional for submit, required for status/resume" value={jobId} onChange={(event) => setJobId(event.target.value)} />
                </div>
                <div className="form-group">
                    <label className="form-label" htmlFor="adversarial-idempotency">Adversarial Idempotency Key</label>
                    <input id="adversarial-idempotency" className="form-input" placeholder="Optional stable key" value={idempotencyKey} onChange={(event) => setIdempotencyKey(event.target.value)} />
                </div>
            </div>

            <div className="form-group">
                <label className="form-label" htmlFor="adversarial-query">Adversarial Query</label>
                <textarea id="adversarial-query" className="form-input" rows={3} value={query} onChange={(event) => setQuery(event.target.value)} />
            </div>

            <div style={{ display: 'flex', gap: 'var(--space-3)', flexWrap: 'wrap' }}>
                <button type="button" className="btn btn-primary" onClick={submit} disabled={loading}>Run Adversarial Flow</button>
                <button type="button" className="btn btn-secondary" onClick={checkStatus} disabled={loading}>Check Adversarial Status</button>
                <button type="button" className="btn btn-secondary" onClick={resume} disabled={loading}>Resume Adversarial Job</button>
            </div>

            {response && (
                <div style={{ marginTop: 'var(--space-5)' }}>
                    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: 'var(--space-3)', marginBottom: 'var(--space-4)' }}>
                        <span className="form-input" aria-label="Adversarial job id">{response.job.job_id}</span>
                        <span className="form-input" aria-label="Adversarial tenant">{response.tenant_id}</span>
                        <span className="form-input" aria-label="Adversarial checkpoint count">{response.metadata.checkpoint_count ?? response.job.completed_steps.length} checkpoint(s)</span>
                    </div>

                    {response.error && <div className="config-alert config-alert-error">{response.error}</div>}

                    {steps.length > 0 && (
                        <div>
                            <h4>Four Phase Trace</h4>
                            {steps.map((step, index) => (
                                <article key={`${phaseName(step, index)}-${index}`} className="config-item-card">
                                    <div className="config-item-header">
                                        <span className="config-item-label">{phaseName(step, index)}</span>
                                        <span className={`badge ${step.success === false ? 'badge-error' : 'badge-success'}`}>{step.success === false ? 'failed' : 'completed'}</span>
                                    </div>
                                    <p style={{ whiteSpace: 'pre-wrap' }}>{step.content || 'No phase output returned.'}</p>
                                </article>
                            ))}
                        </div>
                    )}

                    {counterarguments.length > 0 && (
                        <div style={{ marginTop: 'var(--space-4)' }}>
                            <h4>Counterarguments</h4>
                            {counterarguments.map((item, index) => (
                                <article key={`counterargument-${index}`} className="config-item-card">
                                    <p>{recordLabel(item, `Counterargument ${index + 1}`)}</p>
                                </article>
                            ))}
                        </div>
                    )}

                    {response.result.answer && (
                        <article className="config-item-card" style={{ marginTop: 'var(--space-4)' }}>
                            <div className="config-item-header">
                                <span className="config-item-label">Synthesis</span>
                                <span className="badge badge-info">verified: {String(response.result.metadata?.verified ?? false)}</span>
                            </div>
                            <p style={{ whiteSpace: 'pre-wrap' }}>{response.result.answer}</p>
                        </article>
                    )}
                </div>
            )}
        </section>
    );
}
