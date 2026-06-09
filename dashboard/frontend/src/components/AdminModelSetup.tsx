import { useCallback, useEffect, useMemo, useState } from 'react';
import type { AdminModelConfig, AdminModelValidation, ConfigAuditRecord } from '../hooks/useApi';
import { useAdminModels } from '../hooks/useApi';

function formatLabel(key: string): string {
    return key
        .replace(/^rag_/, '')
        .replace(/^jina_/, '')
        .replace(/^openai_/, 'openai_')
        .replace(/_/g, ' ')
        .replace(/\b\w/g, character => character.toUpperCase());
}

function formatValue(value: unknown): string {
    if (value === null || value === undefined) return '';
    if (typeof value === 'boolean') return value ? 'true' : 'false';
    if (typeof value === 'object') return JSON.stringify(value);
    return String(value);
}

function parseDraftValue(original: unknown, draftValue: string): unknown {
    if (typeof original === 'boolean') return draftValue === 'true';
    if (typeof original === 'number') return Number(draftValue);
    return draftValue;
}

function auditTime(record: ConfigAuditRecord): string {
    const parsed = new Date(record.set_at);
    return Number.isNaN(parsed.getTime()) ? record.set_at : parsed.toLocaleString();
}

export function AdminModelSetup() {
    const { loading, error, getModels, validateModels, saveModel, resetModels } = useAdminModels();
    const [tenantId, setTenantId] = useState('default');
    const [subjectId, setSubjectId] = useState('dashboard-admin');
    const [models, setModels] = useState<AdminModelConfig[]>([]);
    const [auditHistory, setAuditHistory] = useState<ConfigAuditRecord[]>([]);
    const [activeModelId, setActiveModelId] = useState('embedding');
    const [drafts, setDrafts] = useState<Record<string, string>>({});
    const [bannerDismissed, setBannerDismissed] = useState<Record<string, boolean>>({});
    const [validation, setValidation] = useState<AdminModelValidation | null>(null);
    const [message, setMessage] = useState<{ type: 'success' | 'error'; text: string } | null>(null);

    const activeModel = useMemo(
        () => models.find(model => model.id === activeModelId) ?? models[0],
        [activeModelId, models]
    );

    const pendingUpdates = useMemo(() => {
        if (!activeModel) return {};
        return Object.fromEntries(
            Object.entries(drafts).map(([key, value]) => [
                key,
                parseDraftValue(activeModel.values[key], value),
            ])
        );
    }, [activeModel, drafts]);

    const hasChanges = Object.keys(pendingUpdates).length > 0;

    const loadModels = useCallback(async () => {
        const response = await getModels(tenantId, subjectId);
        if (!response) return;
        setModels(response.models);
        setAuditHistory(response.audit_history);
        setActiveModelId(current => response.models.some(model => model.id === current)
            ? current
            : response.models[0]?.id ?? 'embedding');
    }, [getModels, subjectId, tenantId]);

    useEffect(() => {
        void Promise.resolve().then(loadModels);
    }, [loadModels]);

    const handleDraftChange = (key: string, value: string) => {
        setDrafts(previous => ({ ...previous, [key]: value }));
        setValidation(null);
        setMessage(null);
    };

    const handleValidate = async () => {
        const result = await validateModels(tenantId, subjectId, pendingUpdates);
        if (!result) return;
        setValidation(result);
        setMessage({
            type: result.valid ? 'success' : 'error',
            text: result.valid ? 'Model setup passed pre-flight validation' : 'Model setup has validation errors',
        });
    };

    const handleSave = async () => {
        if (!activeModel || !hasChanges) return;
        const result = validation?.valid ? validation : await validateModels(tenantId, subjectId, pendingUpdates);
        if (!result?.valid) {
            setValidation(result ?? null);
            setMessage({ type: 'error', text: 'Fix validation errors before saving' });
            return;
        }
        const response = await saveModel(tenantId, subjectId, activeModel.id, pendingUpdates);
        if (!response) return;
        setModels(response.models);
        setAuditHistory(response.audit_history);
        setDrafts({});
        setValidation(null);
        setMessage({ type: 'success', text: 'Model setup saved as runtime overrides' });
    };

    const handleReset = async () => {
        if (!activeModel) return;
        const response = await resetModels(tenantId, subjectId, [activeModel.id]);
        if (!response) return;
        setModels(response.models);
        setAuditHistory(response.audit_history);
        setDrafts({});
        setValidation(null);
        setMessage({ type: 'success', text: `${activeModel.label} overrides reset` });
    };

    const renderInput = (key: string, value: unknown) => {
        const currentValue = key in drafts ? drafts[key] : formatValue(value);
        if (typeof value === 'boolean') {
            return (
                <select
                    className="form-input"
                    value={currentValue}
                    onChange={event => handleDraftChange(key, event.target.value)}
                >
                    <option value="true">Enabled</option>
                    <option value="false">Disabled</option>
                </select>
            );
        }
        return (
            <input
                className="form-input"
                type={typeof value === 'number' ? 'number' : 'text'}
                value={currentValue}
                onChange={event => handleDraftChange(key, event.target.value)}
            />
        );
    };

    return (
        <div className="animate-fadeIn">
            <div className="page-header" style={{ display: 'flex', justifyContent: 'space-between', gap: 'var(--space-4)', alignItems: 'flex-start' }}>
                <div>
                    <h2>Admin Model Setup</h2>
                    <p>Validate and save runtime model overrides without provider lifecycle side effects.</p>
                </div>
                <button type="button" className="btn btn-secondary" onClick={loadModels} disabled={loading}>Refresh</button>
            </div>

            <div className="card" style={{ marginBottom: 'var(--space-6)' }}>
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 'var(--space-4)' }}>
                    <label className="form-group">
                        <span className="form-label">Tenant</span>
                        <input className="form-input" value={tenantId} onChange={event => setTenantId(event.target.value)} />
                    </label>
                    <label className="form-group">
                        <span className="form-label">Admin Subject</span>
                        <input className="form-input" value={subjectId} onChange={event => setSubjectId(event.target.value)} />
                    </label>
                </div>
            </div>

            {(error || message) && (
                <div className={`config-alert ${error || message?.type === 'error' ? 'config-alert-error' : 'config-alert-success'}`}>
                    {error || message?.text}
                </div>
            )}

            <div style={{ display: 'grid', gridTemplateColumns: '260px 1fr', gap: 'var(--space-6)' }}>
                <aside className="config-sidebar" style={{ position: 'static' }}>
                    <div className="config-sidebar-header">
                        <span>Model Groups</span>
                        <span className="config-sidebar-count">{models.length}</span>
                    </div>
                    <nav className="config-sidebar-nav">
                        {models.map(model => (
                            <button
                                key={model.id}
                                className={`config-sidebar-item ${activeModel?.id === model.id ? 'active' : ''}`}
                                type="button"
                                onClick={() => { setActiveModelId(model.id); setDrafts({}); setValidation(null); }}
                            >
                                <span className="config-sidebar-item-label">{model.label}</span>
                                <span className={`badge ${model.validation_status === 'ready' ? 'badge-success' : 'badge-warning'}`}>
                                    {model.validation_status}
                                </span>
                            </button>
                        ))}
                    </nav>
                </aside>

                <main className="card">
                    {!activeModel ? (
                        <div className="empty-state">No admin model setup data loaded.</div>
                    ) : (
                        <>
                            <div className="card-header">
                                <div>
                                    <h3>{activeModel.label}</h3>
                                    <p style={{ fontSize: 'var(--text-sm)' }}>{activeModel.provider_kind} configuration</p>
                                </div>
                                <span className="badge badge-info">No lifecycle mutation</span>
                            </div>
                            {(activeModel.id === 'embedding' && !bannerDismissed.embedding) && (
                                <div className="deprecation-banner" data-testid="deprecation-banner-embedding">
                                    <span className="deprecation-banner-text">
                                        {'⚠\uFE0F'} Deprecated: Embedding and reranker model selection has moved to Configuration → Provider Selection. These settings will be removed in a future update.
                                    </span>
                                    <button
                                        className="deprecation-banner-dismiss"
                                        type="button"
                                        onClick={() => setBannerDismissed(prev => ({ ...prev, embedding: true }))}
                                        aria-label="Dismiss deprecation notice"
                                    >
                                        {'\u2715'}
                                    </button>
                                </div>
                            )}
                            {(activeModel.id === 'reranker' && !bannerDismissed.reranker) && (
                                <div className="deprecation-banner" data-testid="deprecation-banner-reranker">
                                    <span className="deprecation-banner-text">
                                        {'⚠\uFE0F'} Deprecated: Embedding and reranker model selection has moved to Configuration → Provider Selection. These settings will be removed in a future update.
                                    </span>
                                    <button
                                        className="deprecation-banner-dismiss"
                                        type="button"
                                        onClick={() => setBannerDismissed(prev => ({ ...prev, reranker: true }))}
                                        aria-label="Dismiss deprecation notice"
                                    >
                                        {'\u2715'}
                                    </button>
                                </div>
                            )}
                            <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-4)' }}>
                                {activeModel.config_keys.map(key => (
                                    <div key={key} className="config-item-card" style={{ borderColor: key in drafts ? 'rgba(99, 102, 241, 0.3)' : undefined }}>
                                        <div className="config-item-header">
                                            <span className="config-item-label">{formatLabel(key)}</span>
                                            {key in drafts && <span className="config-item-modified-badge">Modified</span>}
                                        </div>
                                        {renderInput(key, activeModel.values[key])}
                                        {validation?.errors[key] && (
                                            <p style={{ color: 'var(--color-error)', fontSize: 'var(--text-xs)', marginTop: 'var(--space-2)' }}>
                                                {validation.errors[key]}
                                            </p>
                                        )}
                                    </div>
                                ))}
                            </div>
                            <div style={{ display: 'flex', gap: 'var(--space-3)', marginTop: 'var(--space-6)', flexWrap: 'wrap' }}>
                                <button type="button" className="btn btn-secondary" onClick={handleValidate} disabled={loading || !hasChanges}>Validate</button>
                                <button type="button" className="btn btn-primary" onClick={handleSave} disabled={loading || !hasChanges}>Save Overrides</button>
                                <button type="button" className="btn btn-secondary" onClick={() => { setDrafts({}); setValidation(null); }} disabled={loading || !hasChanges}>Discard</button>
                                <button type="button" className="btn btn-secondary" onClick={handleReset} disabled={loading}>Reset Group</button>
                            </div>
                        </>
                    )}
                </main>
            </div>

            <section className="config-audit-panel" style={{ marginTop: 'var(--space-6)' }}>
                <div className="config-audit-header">
                    <div>
                        <h3>Model Setup Audit History</h3>
                        <p>Runtime override changes filtered to model setup keys.</p>
                    </div>
                </div>
                {auditHistory.length === 0 ? (
                    <div className="config-audit-empty">No model setup override changes recorded yet.</div>
                ) : (
                    <div className="config-audit-list">
                        {auditHistory.slice(0, 12).map(record => (
                            <div className="config-audit-row" key={record.id}>
                                <div className="config-audit-row-main">
                                    <span className="config-audit-key">{formatLabel(record.config_key)}</span>
                                    <span className="config-audit-change">{formatValue(record.old_value)} -&gt; {formatValue(record.new_value)}</span>
                                </div>
                                <div className="config-audit-meta">
                                    <span>{record.actor}</span>
                                    <span>{auditTime(record)}</span>
                                </div>
                            </div>
                        ))}
                    </div>
                )}
            </section>
        </div>
    );
}
