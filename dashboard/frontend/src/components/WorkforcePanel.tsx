import { useEffect, useRef, useState } from 'react';
import { useTenant } from '../context/useTenant';
import { useAgentTools, useWorkforce } from '../hooks/useApi';
import type { AgentToolDescriptor, WorkforceResponse, WorkforceTaskType } from '../hooks/useApi';

function nextWorkforceJobId(): string {
    return `workforce-ui-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;
}

const TASK_TYPES: WorkforceTaskType[] = ['search', 'document', 'code', 'multimodal'];

function resultCount(response: WorkforceResponse | null): number {
    return response?.result.results?.length ?? 0;
}

function statusBadge(status: string | undefined): string {
    if (status === 'completed') return 'badge-success';
    if (status === 'failed') return 'badge-error';
    if (status === 'running' || status === 'processing') return 'badge-warning';
    return 'badge-info';
}

function toolBadge(tool: AgentToolDescriptor): string {
    if (!tool.available || !tool.policy.enabled) return 'badge-error';
    if (tool.policy.requires_confirmation) return 'badge-warning';
    return 'badge-success';
}

function toolStatus(tool: AgentToolDescriptor): string {
    if (!tool.policy.enabled) return 'disabled by policy';
    if (!tool.available) return tool.unavailable_reason || 'dependency unavailable';
    if (tool.policy.requires_confirmation) return 'requires confirmation';
    return 'available';
}

export function WorkforcePanel() {
    const { tenantId } = useTenant();
    return <WorkforcePanelBody key={tenantId} />;
}

function WorkforcePanelBody() {
    const { loading, error, submitWorkforce, getWorkforceJob, resumeWorkforce, wasLastSubmitRecoverable } = useWorkforce();
    const { loading: toolsLoading, error: toolsError, loadTools } = useAgentTools();
    const jobRequestSeq = useRef(0);
    const toolsRequestSeq = useRef(0);
    const mounted = useRef(true);

    useEffect(() => {
        mounted.current = true;
        return () => {
            mounted.current = false;
            jobRequestSeq.current += 1;
            toolsRequestSeq.current += 1;
        };
    }, []);

    const nextJobRequest = () => {
        jobRequestSeq.current += 1;
        return jobRequestSeq.current;
    };

    const isCurrentJobRequest = (requestId: number) => mounted.current && jobRequestSeq.current === requestId;

    const nextToolsRequest = () => {
        toolsRequestSeq.current += 1;
        return toolsRequestSeq.current;
    };

    const isCurrentToolsRequest = (requestId: number) => mounted.current && toolsRequestSeq.current === requestId;
    const [taskType, setTaskType] = useState<WorkforceTaskType>('search');
    const [taskId, setTaskId] = useState('task-1');
    const [objective, setObjective] = useState('Search tenant evidence and summarize the result.');
    const [content, setContent] = useState('');
    const [collection, setCollection] = useState('general');
    const [jobId, setJobId] = useState('');
    const [idempotencyKey, setIdempotencyKey] = useState('');
    const [response, setResponse] = useState<WorkforceResponse | null>(null);
    const [tools, setTools] = useState<AgentToolDescriptor[] | null>(null);
    const [message, setMessage] = useState<string | null>(null);
    const [messageKind, setMessageKind] = useState<'success' | 'error'>('success');

    const showMessage = (text: string, kind: 'success' | 'error' = 'success') => {
        setMessage(text);
        setMessageKind(kind);
    };

    const submit = async () => {
        if (!taskId.trim() || !objective.trim()) {
            showMessage('Task id and objective are required.', 'error');
            return;
        }
        const requestId = nextJobRequest();
        setMessage(null);
        setResponse(null);
        const hadExistingJobId = Boolean(jobId.trim());
        const resolvedJobId = jobId.trim() || nextWorkforceJobId();
        setJobId(resolvedJobId);
        const result = await submitWorkforce({
            collection: collection.trim() || 'general',
            job_id: resolvedJobId,
            ...(idempotencyKey.trim() ? { idempotency_key: idempotencyKey.trim() } : {}),
            metadata: { surface: 'dashboard_chat_workforce' },
            tasks: [
                {
                    task_id: taskId.trim(),
                    task_type: taskType,
                    objective: objective.trim(),
                    content,
                    metadata: { source: 'dashboard_chat' },
                },
            ],
        });
        if (result && isCurrentJobRequest(requestId)) {
            setResponse(result);
            setJobId(result.job.job_id);
            showMessage(`Workforce job ${result.job.job_id} ${result.job.status}`);
            return;
        }
        if (isCurrentJobRequest(requestId) && wasLastSubmitRecoverable()) {
            const recovered = await getWorkforceJob(resolvedJobId);
            if (recovered && isCurrentJobRequest(requestId)) {
                setResponse(recovered);
                setJobId(recovered.job.job_id);
                const prefix = hadExistingJobId ? 'Recovered workforce job' : 'Recovered generated workforce job';
                showMessage(`${prefix} ${recovered.job.job_id} ${recovered.job.status} after submit response was unavailable.`);
            }
        }
    };

    const checkStatus = async () => {
        if (!jobId.trim()) {
            showMessage('Job id is required to check status.', 'error');
            return;
        }
        const requestId = nextJobRequest();
        setMessage(null);
        const result = await getWorkforceJob(jobId.trim());
        if (result && isCurrentJobRequest(requestId)) {
            setResponse(result);
            showMessage(`Workforce job ${result.job.job_id} ${result.job.status}`);
        }
    };

    const resume = async () => {
        if (!jobId.trim()) {
            showMessage('Job id is required to resume.', 'error');
            return;
        }
        const requestId = nextJobRequest();
        setMessage(null);
        const result = await resumeWorkforce(jobId.trim());
        if (result && isCurrentJobRequest(requestId)) {
            setResponse(result);
            showMessage(`Workforce job ${result.job.job_id} ${result.job.status}`);
        }
    };

    const loadToolRegistry = async () => {
        const requestId = nextToolsRequest();
        const result = await loadTools({ collection: collection.trim() || 'general' });
        if (result && isCurrentToolsRequest(requestId)) setTools(result.tools);
    };

    const alertText = error || toolsError || message;
    const alertKind = error || toolsError || messageKind === 'error' ? 'config-alert-error' : 'config-alert-success';

    return (
        <section className="card" style={{ marginTop: 'var(--space-6)' }}>
            <div className="card-header">
                <div>
                    <h3>Agent Workforce</h3>
                    <p style={{ fontSize: 'var(--text-sm)' }}>Submit bounded tasks, read durable job status, and resume execution only through the explicit resume endpoint.</p>
                </div>
                {response && <span className={`badge ${statusBadge(response.job.status)}`}>{response.job.status}</span>}
            </div>

            {alertText && (
                <div className={`config-alert ${alertKind}`}>
                    {alertText}
                </div>
            )}

            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 'var(--space-4)' }}>
                <div className="form-group">
                    <label className="form-label" htmlFor="workforce-task-type">Task Type</label>
                    <select id="workforce-task-type" className="form-input" value={taskType} onChange={(event) => setTaskType(event.target.value as WorkforceTaskType)}>
                        {TASK_TYPES.map((type) => <option key={type} value={type}>{type}</option>)}
                    </select>
                </div>
                <div className="form-group">
                    <label className="form-label" htmlFor="workforce-task-id">Task ID</label>
                    <input id="workforce-task-id" className="form-input" value={taskId} onChange={(event) => setTaskId(event.target.value)} />
                </div>
                <div className="form-group">
                    <label className="form-label" htmlFor="workforce-collection">Collection</label>
                    <input id="workforce-collection" className="form-input" value={collection} onChange={(event) => setCollection(event.target.value)} />
                </div>
                <div className="form-group">
                    <label className="form-label" htmlFor="workforce-job-id">Job ID</label>
                    <input id="workforce-job-id" className="form-input" placeholder="Optional for submit, required for status/resume" value={jobId} onChange={(event) => setJobId(event.target.value)} />
                </div>
            </div>

            <div className="form-group">
                <label className="form-label" htmlFor="workforce-objective">Objective</label>
                <textarea id="workforce-objective" className="form-input" rows={2} value={objective} onChange={(event) => setObjective(event.target.value)} />
            </div>
            <div className="form-group">
                <label className="form-label" htmlFor="workforce-content">Content</label>
                <textarea id="workforce-content" className="form-input" rows={3} value={content} onChange={(event) => setContent(event.target.value)} />
            </div>
            <div className="form-group">
                <label className="form-label" htmlFor="workforce-idempotency">Idempotency Key</label>
                <input id="workforce-idempotency" className="form-input" placeholder="Optional stable key" value={idempotencyKey} onChange={(event) => setIdempotencyKey(event.target.value)} />
            </div>

            <div style={{ display: 'flex', gap: 'var(--space-3)', flexWrap: 'wrap' }}>
                <button type="button" className="btn btn-primary" onClick={submit} disabled={loading}>Submit Workforce Task</button>
                <button type="button" className="btn btn-secondary" onClick={checkStatus} disabled={loading}>Check Job Status</button>
                <button type="button" className="btn btn-secondary" onClick={resume} disabled={loading}>Resume Job</button>
                <button type="button" className="btn btn-secondary" onClick={loadToolRegistry} disabled={toolsLoading}>Load Available Tools</button>
            </div>

            {tools && (
                <div style={{ marginTop: 'var(--space-5)' }}>
                    <h4>Available Tools</h4>
                    {tools.length === 0 ? (
                        <p className="empty-state">No tools are registered for this tenant.</p>
                    ) : tools.map((tool) => (
                        <article key={tool.name} className="config-item-card">
                            <div className="config-item-header">
                                <span className="config-item-label">{tool.name}</span>
                                <span className={`badge ${toolBadge(tool)}`}>{toolStatus(tool)}</span>
                            </div>
                            <p>{tool.description || 'No description provided.'}</p>
                        </article>
                    ))}
                </div>
            )}

            {response && (
                <div style={{ marginTop: 'var(--space-5)' }}>
                    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: 'var(--space-3)', marginBottom: 'var(--space-4)' }}>
                        <span className="form-input" aria-label="Workforce job id">{response.job.job_id}</span>
                        <span className="form-input" aria-label="Workforce tenant">{response.tenant_id}</span>
                        <span className="form-input" aria-label="Workforce result count">{resultCount(response)} result(s)</span>
                    </div>
                    {response.result.results?.map((item) => (
                        <article key={item.task_id} className="config-item-card">
                            <div className="config-item-header">
                                <span className="config-item-label">{item.task_id} / {item.agent_id}</span>
                                <span className={`badge ${item.success ? 'badge-success' : 'badge-error'}`}>{item.success ? 'success' : 'failed'}</span>
                            </div>
                            <p style={{ whiteSpace: 'pre-wrap' }}>{item.output || item.error || 'No output returned'}</p>
                        </article>
                    ))}
                </div>
            )}
        </section>
    );
}
