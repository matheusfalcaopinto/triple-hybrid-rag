import { useState, useEffect, useCallback, useRef } from 'react';
import { useLlmProfiles } from '../hooks/useApi';
import type { StructuredOutputResponse } from '../hooks/useApi';
import { useTenant } from '../context/useTenant';
import type {
    LlmProviderProfile,
    LlmProfileReadinessResponse,
    LlmProviderType,
    LlmReadinessStatus,
    LlmProfileCreatePayload,
    LlmProfileUpdatePayload,
    ProviderKind,
} from '../types';

const PRESET_CATALOG: Record<LlmProviderType, {
    icon: React.ReactNode;
    display_name: string;
    description: string;
    requires_api_key: boolean;
    default_base_url: string;
    default_model: string;
}> = {
    openai_compatible: {
        icon: (
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" width="22" height="22">
                <circle cx="12" cy="12" r="10" />
                <line x1="2" y1="12" x2="22" y2="12" />
                <path d="M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z" />
            </svg>
        ),
        display_name: 'OpenAI-Compatible',
        description: 'Any OpenAI-compatible API endpoint',
        requires_api_key: true,
        default_base_url: 'https://api.openai.com/v1',
        default_model: 'gpt-4.1-mini',
    },
    local_vrag: {
        icon: (
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" width="22" height="22">
                <rect x="2" y="3" width="20" height="14" rx="2" ry="2" />
                <line x1="8" y1="21" x2="16" y2="21" />
                <line x1="12" y1="17" x2="12" y2="21" />
                <path d="M6 8h.01M10 8h.01M14 8h.01M18 8h.01" />
            </svg>
        ),
        display_name: 'Local VRAG',
        description: 'Local Vision-RAG inference server',
        requires_api_key: false,
        default_base_url: 'https://localhost:8087/v1',
        default_model: 'Qwen3.5-4B-Q4_K_M.gguf',
    },
    ollama: {
        icon: (
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" width="22" height="22">
                <polyline points="4 17 10 11 4 5" />
                <line x1="12" y1="19" x2="20" y2="19" />
            </svg>
        ),
        display_name: 'Ollama',
        description: 'Local Ollama server at localhost:11434',
        requires_api_key: false,
        default_base_url: 'http://localhost:11434/v1',
        default_model: 'llama3.2',
    },
    anthropic: {
        icon: (
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" width="22" height="22">
                <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z" />
            </svg>
        ),
        display_name: 'Anthropic',
        description: 'Anthropic Claude models via API',
        requires_api_key: true,
        default_base_url: 'https://api.anthropic.com/v1',
        default_model: 'claude-3-5-sonnet-latest',
    },
};

const READINESS_LABELS: Record<LlmReadinessStatus, { label: string; cls: string }> = {
    not_ready: { label: 'Not Ready', cls: 'badge-error' },
    degraded: { label: 'Degraded', cls: 'badge-warning' },
    checking: { label: 'Checking...', cls: 'badge-warning' },
    ready: { label: 'Ready', cls: 'badge-success' },
    failed: { label: 'Failed', cls: 'badge-error' },
};

const CONDITION_ORDER = [
    'Configured',
    'PolicyAllowed',
    'EndpointSafe',
    'Reachable',
    'Authenticated',
    'ModelCompatible',
    'Ready',
];

const DEFAULT_STRUCTURED_SCHEMA = JSON.stringify({
    type: 'object',
    additionalProperties: false,
    required: ['answer'],
    properties: {
        answer: { type: 'string' },
    },
}, null, 2);

interface FormState {
    display_name: string;
    provider_type: LlmProviderType;
    provider_kind: ProviderKind;
    base_url: string;
    model: string;
    api_key: string;
    clear_api_key: boolean;
    dimensions: number;
    task_query: string;
    task_passage: string;
    top_n: number;
}

const EMPTY_FORM: FormState = {
    display_name: '',
    provider_type: 'openai_compatible',
    provider_kind: 'llm',
    base_url: '',
    model: '',
    api_key: '',
    clear_api_key: false,
    dimensions: 1024,
    task_query: '',
    task_passage: '',
    top_n: 10,
};

function fillFormFromPreset(type: LlmProviderType, kind: ProviderKind = 'llm'): FormState {
    const preset = PRESET_CATALOG[type];
    return {
        ...EMPTY_FORM,
        provider_type: type,
        provider_kind: kind,
        base_url: preset.default_base_url,
        model: preset.default_model,
        display_name: '',
    };
}

function fillFormFromProfile(profile: LlmProviderProfile): FormState {
    return {
        display_name: profile.display_name,
        provider_type: profile.provider_type,
        provider_kind: (profile.provider_kind as ProviderKind) || 'llm',
        base_url: profile.base_url,
        model: profile.model,
        api_key: '',
        clear_api_key: false,
        dimensions: profile.dimensions ?? 1024,
        task_query: profile.task_query ?? '',
        task_passage: profile.task_passage ?? '',
        top_n: profile.top_n ?? 10,
    };
}

function formatTime(iso: string | null): string {
    if (!iso) return 'Never';
    try {
        return new Date(iso).toLocaleString();
    } catch {
        return 'Invalid date';
    }
}

function truncateUrl(url: string, max = 40): string {
    if (url.length <= max) return url;
    return url.slice(0, max) + '…';
}

interface ProvidersPageScopeProps {
    selectedKind: ProviderKind;
    setSelectedKind: (kind: ProviderKind) => void;
}

export function ProvidersPage() {
    const { tenantId, subjectId } = useTenant();
    const [selectedKind, setSelectedKind] = useState<ProviderKind>('llm');
    const scopeKey = `${tenantId}\u0000${subjectId}\u0000${selectedKind}`;

    return (
        <ProvidersPageScope
            key={scopeKey}
            selectedKind={selectedKind}
            setSelectedKind={setSelectedKind}
        />
    );
}

function ProvidersPageScope({ selectedKind, setSelectedKind }: ProvidersPageScopeProps) {
    const mainHook = useLlmProfiles();
    const {
        loading,
        error,
        fetchProfiles,
        createProfile,
        updateProfile,
        deleteProfile,
        checkReadiness,
        activateProfile,
        deactivateProfile,
        generateStructuredOutput,
    } = mainHook;

    const { fetchProfiles: fetchAllProfiles } = useLlmProfiles();

    const { tenantId } = useTenant();
    const structuredAbortRef = useRef<AbortController | null>(null);

    const [profiles, setProfiles] = useState<LlmProviderProfile[]>([]);
    const [activeProfileId, setActiveProfileId] = useState<string | null>(null);
    const [listWarnings, setListWarnings] = useState<string[]>([]);
    const [kindCounts, setKindCounts] = useState<Record<ProviderKind, number>>({
        llm: 0,
        embedding: 0,
        reranker: 0,
        ocr: 0,
    });

    const [modalOpen, setModalOpen] = useState(false);
    const [modalMode, setModalMode] = useState<'create' | 'edit'>('create');
    const [editingId, setEditingId] = useState<string | null>(null);
    const [form, setForm] = useState<FormState>(EMPTY_FORM);
    const [saving, setSaving] = useState(false);
    const [formError, setFormError] = useState<string | null>(null);

    const [readinessState, setReadinessState] = useState<Record<string, {
        loading: boolean;
        result: LlmProfileReadinessResponse | null;
        error: string | null;
    }>>({});

    const [deleteConfirm, setDeleteConfirm] = useState<string | null>(null);

    const [structuredPrompt, setStructuredPrompt] = useState('Return a concise JSON answer for the active tenant.');
    const [structuredSchema, setStructuredSchema] = useState(DEFAULT_STRUCTURED_SCHEMA);
    const [structuredMaxTokens, setStructuredMaxTokens] = useState(256);
    const [structuredResult, setStructuredResult] = useState<StructuredOutputResponse | null>(null);
    const [structuredError, setStructuredError] = useState<string | null>(null);
    const [structuredGenerating, setStructuredGenerating] = useState(false);

    const loadProfiles = useCallback(async () => {
        const data = await fetchProfiles(selectedKind);
        if (data) {
            setProfiles(data.profiles || []);
            setActiveProfileId(data.active_profile_id);
            setListWarnings(data.warnings || []);
        }
    }, [fetchProfiles, selectedKind]);

    const loadAllProfilesForCounts = useCallback(async () => {
        const data = await fetchAllProfiles();
        if (data?.profiles) {
            const counts: Record<ProviderKind, number> = { llm: 0, embedding: 0, reranker: 0, ocr: 0 };
            for (const p of data.profiles) {
                const k = p.provider_kind as ProviderKind;
                if (k && k in counts) counts[k]++;
            }
            setKindCounts(counts);
        }
    }, [fetchAllProfiles]);

    useEffect(() => {
        loadProfiles();
    }, [loadProfiles]);

    useEffect(() => {
        loadAllProfilesForCounts();
    }, [loadAllProfilesForCounts]);

    useEffect(() => {
        structuredAbortRef.current?.abort();
        structuredAbortRef.current = null;
        setStructuredResult(null);
        setStructuredError(null);
        setStructuredGenerating(false);
        return () => {
            structuredAbortRef.current?.abort();
            structuredAbortRef.current = null;
        };
    }, [tenantId]);

    profiles.find(p => p.id === activeProfileId);

    const openCreateModal = useCallback((providerType?: LlmProviderType) => {
        setModalMode('create');
        setEditingId(null);
        setForm(providerType ? fillFormFromPreset(providerType, selectedKind) : { ...EMPTY_FORM, provider_kind: selectedKind });
        setFormError(null);
        setModalOpen(true);
    }, [selectedKind]);

    const openEditModal = useCallback((profile: LlmProviderProfile) => {
        setModalMode('edit');
        setEditingId(profile.id);
        setForm(fillFormFromProfile(profile));
        setFormError(null);
        setModalOpen(true);
    }, []);

    const closeModal = useCallback(() => {
        setModalOpen(false);
        setEditingId(null);
        setForm(EMPTY_FORM);
        setFormError(null);
    }, []);

    const handleSubmit = useCallback(async () => {
        if (!form.display_name.trim()) {
            setFormError('Display name is required.');
            return;
        }
        if (!form.base_url.trim()) {
            setFormError('Base URL is required.');
            return;
        }
        if (!form.model.trim()) {
            setFormError('Model name is required.');
            return;
        }
        if (form.provider_kind === 'embedding') {
            if (!form.dimensions || form.dimensions < 256 || form.dimensions > 4096) {
                setFormError('Dimensions must be between 256 and 4096.');
                return;
            }
        }
        if (form.provider_kind === 'reranker') {
            if (!form.top_n || form.top_n < 1 || form.top_n > 100) {
                setFormError('Top N must be between 1 and 100.');
                return;
            }
        }

        setSaving(true);
        setFormError(null);

        try {
            if (modalMode === 'create') {
                const payload: LlmProfileCreatePayload = {
                    provider_type: form.provider_type,
                    provider_kind: form.provider_kind,
                    display_name: form.display_name.trim(),
                    base_url: form.base_url.trim(),
                    model: form.model.trim(),
                };
                if (form.api_key) {
                    payload.api_key = form.api_key;
                }
                if (form.provider_kind === 'embedding') {
                    payload.dimensions = form.dimensions;
                    payload.task_query = form.task_query.trim() || undefined;
                    payload.task_passage = form.task_passage.trim() || undefined;
                }
                if (form.provider_kind === 'reranker') {
                    payload.top_n = form.top_n;
                }
                const result = await createProfile(payload);
                if (result) {
                    await loadProfiles();
                    closeModal();
                } else {
                    setFormError('Failed to create profile. Check the backend logs.');
                }
            } else if (editingId) {
                const payload: LlmProfileUpdatePayload = {
                    display_name: form.display_name.trim(),
                    base_url: form.base_url.trim(),
                    model: form.model.trim(),
                };
                if (form.clear_api_key) {
                    payload.clear_api_key = true;
                } else if (form.api_key) {
                    payload.api_key = form.api_key;
                }
                if (form.provider_kind === 'embedding') {
                    payload.dimensions = form.dimensions;
                    payload.task_query = form.task_query.trim() || undefined;
                    payload.task_passage = form.task_passage.trim() || undefined;
                }
                if (form.provider_kind === 'reranker') {
                    payload.top_n = form.top_n;
                }
                const result = await updateProfile(editingId, payload);
                if (result) {
                    await loadProfiles();
                    closeModal();
                } else {
                    setFormError('Failed to update profile. Check the backend logs.');
                }
            }
        } finally {
            setSaving(false);
        }
    }, [form, modalMode, editingId, createProfile, updateProfile, loadProfiles, closeModal]);

    const handleDelete = useCallback(async (id: string) => {
        const result = await deleteProfile(id);
        if (result?.deleted) {
            await loadProfiles();
        }
        setDeleteConfirm(null);
    }, [deleteProfile, loadProfiles]);

    const handleCheckReadiness = useCallback(async (id: string) => {
        setReadinessState(prev => ({
            ...prev,
            [id]: { loading: true, result: null, error: null },
        }));
        const result = await checkReadiness(id);
        setReadinessState(prev => ({
            ...prev,
            [id]: {
                loading: false,
                result,
                error: result ? null : 'Readiness check failed',
            },
        }));
        if (result) {
            await loadProfiles();
        }
    }, [checkReadiness, loadProfiles]);

    const handleActivate = useCallback(async (id: string) => {
        const result = await activateProfile(id);
        if (result) {
            await loadProfiles();
        }
    }, [activateProfile, loadProfiles]);

    const handleDeactivate = useCallback(async (id: string) => {
        const result = await deactivateProfile(id);
        if (result) {
            await loadProfiles();
        }
    }, [deactivateProfile, loadProfiles]);

    const handleStructuredGenerate = useCallback(async () => {
        const prompt = structuredPrompt.trim();
        if (!prompt) {
            setStructuredError('Prompt is required.');
            return;
        }
        let jsonSchema: Record<string, unknown>;
        try {
            const parsed = JSON.parse(structuredSchema) as unknown;
            if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
                setStructuredError('JSON schema must be an object.');
                return;
            }
            jsonSchema = parsed as Record<string, unknown>;
        } catch (err) {
            setStructuredError(err instanceof Error ? err.message : 'Invalid JSON schema.');
            return;
        }
        if (!Number.isFinite(structuredMaxTokens) || structuredMaxTokens < 1 || structuredMaxTokens > 2048) {
            setStructuredError('Max output tokens must be between 1 and 2048.');
            return;
        }

        structuredAbortRef.current?.abort();
        const controller = new AbortController();
        structuredAbortRef.current = controller;
        setStructuredGenerating(true);
        setStructuredError(null);
        setStructuredResult(null);
        const result = await generateStructuredOutput({
            prompt,
            json_schema: jsonSchema,
            max_output_tokens: structuredMaxTokens,
        }, controller.signal);
        if (controller.signal.aborted) {
            setStructuredError('Structured output request cancelled.');
        } else if (result) {
            setStructuredResult(result);
        } else {
            setStructuredError('Structured output request failed.');
        }
        if (structuredAbortRef.current === controller) {
            structuredAbortRef.current = null;
        }
        setStructuredGenerating(false);
    }, [generateStructuredOutput, structuredMaxTokens, structuredPrompt, structuredSchema]);

    const handleStructuredCancel = useCallback(() => {
        structuredAbortRef.current?.abort();
        structuredAbortRef.current = null;
        setStructuredGenerating(false);
        setStructuredError('Structured output request cancelled.');
    }, []);

    const readinessBadge = (status: LlmReadinessStatus) => {
        const info = READINESS_LABELS[status] || READINESS_LABELS.not_ready;
        return <span className={`badge ${info.cls}`}>{info.label}</span>;
    };

    return (
        <div className="animate-fadeIn">
            <div className="page-header">
                <h2>LLM Providers</h2>
                <p>Configure and manage AI model providers for answer generation</p>
            </div>

            {error && (
                <div className="error-banner">
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" width="20" height="20">
                        <circle cx="12" cy="12" r="10" />
                        <line x1="15" y1="9" x2="9" y2="15" />
                        <line x1="9" y1="9" x2="15" y2="15" />
                    </svg>
                    <span>{error}</span>
                    <button className="btn btn-secondary btn-sm" onClick={loadProfiles}>Retry</button>
                </div>
            )}

            {loading && profiles.length === 0 && (
                <div style={{ textAlign: 'center', padding: 'var(--space-12)' }}>
                    <div className="spinner" style={{ margin: '0 auto var(--space-4)' }} />
                    <p style={{ color: 'var(--color-text-tertiary)' }}>Loading provider profiles...</p>
                </div>
            )}

            {!loading && (
                <>
                    <div className="kind-tabs">
                        {(['llm', 'embedding', 'reranker', 'ocr'] as ProviderKind[]).map(kind => (
                            <button
                                key={kind}
                                data-testid={`kind-tab-${kind}`}
                                className={`kind-tab${selectedKind === kind ? ' active' : ''}`}
                                onClick={() => setSelectedKind(kind)}
                            >
                                {kind.charAt(0).toUpperCase() + kind.slice(1)}
                                <span className="kind-tab-count">{kindCounts[kind]}</span>
                            </button>
                        ))}
                    </div>

                    <div className="card" style={{ marginBottom: 'var(--space-6)' }}>
                        <div className="card-header">
                            <h3 className="card-title">Provider Catalog</h3>
                        </div>
                        <p style={{ fontSize: 'var(--text-sm)', color: 'var(--color-text-tertiary)', marginBottom: 'var(--space-4)' }}>
                            Select a provider type to add a new profile. Each tenant can have multiple profiles per type.
                        </p>
                        <div className="catalog-grid">
                            {(Object.keys(PRESET_CATALOG) as LlmProviderType[]).map(type => {
                                const preset = PRESET_CATALOG[type];
                                return (
                                    <div
                                        key={type}
                                        className="catalog-card"
                                        onClick={() => openCreateModal(type)}
                                    >
                                        <div className="catalog-card-icon">{preset.icon}</div>
                                        <h4>{preset.display_name}</h4>
                                        <p>{preset.description}</p>
                                        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                                            <span className={`catalog-card-badge ${preset.requires_api_key ? 'api-key' : 'no-key'}`}>
                                                {preset.requires_api_key ? 'API Key Required' : 'No API Key'}
                                            </span>
                                            <span className="btn btn-primary btn-sm" style={{ fontSize: 'var(--text-xs)' }}>
                                                Add Profile
                                            </span>
                                        </div>
                                    </div>
                                );
                            })}
                        </div>
                    </div>

                    <div className="card" style={{ marginBottom: 'var(--space-6)' }}>
                        <div className="card-header">
                            <div>
                                <h3 className="card-title">Structured output</h3>
                                <p style={{ fontSize: 'var(--text-sm)', color: 'var(--color-text-tertiary)', marginTop: 'var(--space-1)' }}>
                                    Generate JSON that follows your schema using the LLM configured for this tenant.
                                </p>
                            </div>
                        </div>
                        <div className="form-group">
                            <label className="form-label" htmlFor="structured-output-prompt">Prompt</label>
                            <textarea
                                id="structured-output-prompt"
                                className="form-input"
                                rows={3}
                                value={structuredPrompt}
                                onChange={(event) => setStructuredPrompt(event.target.value)}
                            />
                        </div>
                        <div className="form-group">
                            <label className="form-label" htmlFor="structured-output-schema">JSON schema</label>
                            <textarea
                                id="structured-output-schema"
                                className="form-input"
                                rows={8}
                                value={structuredSchema}
                                onChange={(event) => setStructuredSchema(event.target.value)}
                                spellCheck={false}
                                style={{ fontFamily: 'var(--font-mono)' }}
                            />
                        </div>
                        <div className="form-group">
                            <label className="form-label" htmlFor="structured-output-max-tokens">Max output tokens</label>
                            <input
                                id="structured-output-max-tokens"
                                className="form-input"
                                type="number"
                                min={1}
                                max={2048}
                                value={structuredMaxTokens}
                                onChange={(event) => setStructuredMaxTokens(Number(event.target.value))}
                            />
                        </div>
                        <div style={{ display: 'flex', gap: 'var(--space-3)', flexWrap: 'wrap' }}>
                            <button className="btn btn-primary" type="button" onClick={() => void handleStructuredGenerate()} disabled={structuredGenerating}>
                                {structuredGenerating ? 'Generating...' : 'Generate structured output'}
                            </button>
                            <button className="btn btn-secondary" type="button" onClick={handleStructuredCancel} disabled={!structuredGenerating}>
                                Cancel structured output
                            </button>
                        </div>
                        {structuredError && (
                            <div className="error-banner" style={{ marginTop: 'var(--space-4)' }}>
                                <span>{structuredError}</span>
                            </div>
                        )}
                        {structuredResult && (
                            <div style={{ marginTop: 'var(--space-4)', padding: 'var(--space-4)', background: 'var(--color-bg-tertiary)', borderRadius: 'var(--radius-lg)' }}>
                                <div style={{ display: 'flex', gap: 'var(--space-2)', flexWrap: 'wrap', marginBottom: 'var(--space-3)' }}>
                                    <span className="badge badge-info">{structuredResult.provider}</span>
                                    <span className="badge badge-purple">{structuredResult.model}</span>
                                    <span className={`badge ${structuredResult.validation.schema_valid ? 'badge-success' : 'badge-error'}`}>schema {structuredResult.validation.schema_valid ? 'valid' : 'invalid'}</span>
                                    <span className={`badge ${structuredResult.validation.output_valid ? 'badge-success' : 'badge-error'}`}>output {structuredResult.validation.output_valid ? 'valid' : 'invalid'}</span>
                                </div>
                                <pre style={{ margin: 0 }}>{JSON.stringify(structuredResult.output, null, 2)}</pre>
                            </div>
                        )}
                    </div>

                    {profiles.length > 0 ? (
                        <div className="profile-grid">
                            {profiles.map(profile => {
                                const isActive = profile.id === activeProfileId;
                                const rs = readinessState[profile.id];
                                return (
                                    <div
                                        key={profile.id}
                                        className={`profile-card${isActive ? ' active' : ''}`}
                                    >
                                        <div className="profile-card-header">
                                            <div>
                                                <h4>{profile.display_name}</h4>
                                                <span className="badge badge-info" style={{ marginTop: 'var(--space-1)' }}>
                                                    {profile.provider_type}
                                                </span>
                                                {profile.provider_kind && (
                                                    <span className={`kind-badge kind-badge-${profile.provider_kind}`} style={{ marginLeft: 'var(--space-2)' }}>
                                                        {profile.provider_kind}
                                                    </span>
                                                )}
                                                {isActive && (
                                                    <span className="badge badge-purple" style={{ marginLeft: 'var(--space-2)' }}>
                                                        Active
                                                    </span>
                                                )}
                                            </div>
                                            <div style={{ textAlign: 'right' }}>
                                                {readinessBadge(profile.readiness_status)}
                                                {profile.readiness_checked_at && (
                                                    <div style={{ fontSize: 'var(--text-xs)', color: 'var(--color-text-tertiary)', marginTop: 'var(--space-1)' }}>
                                                        {formatTime(profile.readiness_checked_at)}
                                                    </div>
                                                )}
                                                {profile.provider_kind === 'embedding' && profile.dimensions && (
                                                    <div style={{ fontSize: 'var(--text-xs)', color: 'var(--color-text-secondary)', marginTop: 'var(--space-1)', fontFamily: 'var(--font-mono)' }}>
                                                        {profile.dimensions}d ✓
                                                    </div>
                                                )}
                                                {profile.provider_kind === 'reranker' && profile.top_n && (
                                                    <div style={{ fontSize: 'var(--text-xs)', color: 'var(--color-text-secondary)', marginTop: 'var(--space-1)', fontFamily: 'var(--font-mono)' }}>
                                                        top {profile.top_n}
                                                    </div>
                                                )}
                                            </div>
                                        </div>

                                        <div className="profile-card-meta">
                                            <div className="profile-card-meta-row">
                                                <span style={{ color: 'var(--color-text-tertiary)' }}>Model:</span>
                                                <code>{profile.model}</code>
                                            </div>
                                            <div className="profile-card-meta-row">
                                                <span style={{ color: 'var(--color-text-tertiary)' }}>URL:</span>
                                                <code>{truncateUrl(profile.base_url)}</code>
                                            </div>
                                            <div className="profile-card-meta-row">
                                                <span style={{ color: 'var(--color-text-tertiary)' }}>API Key:</span>
                                                {profile.has_api_key ? (
                                                    <span className="badge badge-success">Key configured</span>
                                                ) : (
                                                    <span className="badge badge-warning">No API key</span>
                                                )}
                                            </div>
                                        </div>

                                        {rs?.result && (
                                            <div style={{
                                                marginBottom: 'var(--space-4)',
                                                padding: 'var(--space-3)',
                                                background: 'var(--color-bg-tertiary)',
                                                borderRadius: 'var(--radius-md)',
                                            }}>
                                                <div className="conditions-list">
                                                    {CONDITION_ORDER.map(cond => {
                                                        const status = rs.result!.readiness.condition_status[cond];
                                                        const passed = status === true;
                                                        const failed = status === false;
                                                        const isChecking = status === undefined;
                                                        return (
                                                            <div
                                                                key={cond}
                                                                className={`condition-item${passed ? ' passed' : ''}${failed ? ' failed' : ''}${isChecking ? ' checking' : ''}`}
                                                            >
                                                                <span className="condition-icon">
                                                                    {passed ? (
                                                                        <svg viewBox="0 0 24 24" fill="none" stroke="var(--color-success)" strokeWidth="2.5" width="18" height="18">
                                                                            <polyline points="20 6 9 17 4 12" />
                                                                        </svg>
                                                                    ) : failed ? (
                                                                        <svg viewBox="0 0 24 24" fill="none" stroke="var(--color-error)" strokeWidth="2.5" width="18" height="18">
                                                                            <line x1="18" y1="6" x2="6" y2="18" />
                                                                            <line x1="6" y1="6" x2="18" y2="18" />
                                                                        </svg>
                                                                    ) : (
                                                                        <div className="spinner" style={{ width: 16, height: 16, borderWidth: 2 }} />
                                                                    )}
                                                                </span>
                                                                <span className="condition-name">{cond}</span>
                                                                {passed && (
                                                                    <span className="condition-detail">OK</span>
                                                                )}
                                                            </div>
                                                        );
                                                    })}
                                                </div>

                                                {/* Kind-specific readiness conditions */}
                                                {profile.provider_kind === 'embedding' && rs.result!.readiness.condition_status['DimensionsCompatible'] !== undefined && (
                                                    (() => {
                                                        const dimStatus = rs.result!.readiness.condition_status['DimensionsCompatible'];
                                                        const dimPassed = dimStatus === true;
                                                        const dimFailed = dimStatus === false;
                                                        const dimDetail = rs.result!.readiness.conditions?.find(c => c.condition === 'DimensionsCompatible')?.detail;
                                                        return (
                                                            <div style={{ marginTop: 'var(--space-3)' }}>
                                                                <div
                                                                    className={`condition-item${dimPassed ? ' passed' : ''}${dimFailed ? ' failed' : ''}`}
                                                                    data-testid="readiness-dimensions"
                                                                >
                                                                    <span className="condition-icon">
                                                                        {dimPassed ? (
                                                                            <svg viewBox="0 0 24 24" fill="none" stroke="var(--color-success)" strokeWidth="2.5" width="18" height="18">
                                                                                <polyline points="20 6 9 17 4 12" />
                                                                            </svg>
                                                                        ) : (
                                                                            <svg viewBox="0 0 24 24" fill="none" stroke="var(--color-error)" strokeWidth="2.5" width="18" height="18">
                                                                                <line x1="18" y1="6" x2="6" y2="18" />
                                                                                <line x1="6" y1="6" x2="18" y2="18" />
                                                                            </svg>
                                                                        )}
                                                                    </span>
                                                                    <span className="condition-name">Dimensions Compatible</span>
                                                                    {dimDetail && (
                                                                        <span className="condition-detail">{dimDetail}</span>
                                                                    )}
                                                                </div>
                                                            </div>
                                                        );
                                                    })()
                                                )}

                                                {profile.provider_kind === 'reranker' && rs.result!.readiness.condition_status['ModelCompatible'] !== undefined && (
                                                    (() => {
                                                        const modelStatus = rs.result!.readiness.condition_status['ModelCompatible'];
                                                        const modelPassed = modelStatus === true;
                                                        const modelFailed = modelStatus === false;
                                                        const modelDetail = rs.result!.readiness.conditions?.find(c => c.condition === 'ModelCompatible')?.detail;
                                                        return (
                                                            <div style={{ marginTop: 'var(--space-3)' }}>
                                                                <div
                                                                    className={`condition-item${modelPassed ? ' passed' : ''}${modelFailed ? ' failed' : ''}`}
                                                                    data-testid="readiness-model-compat"
                                                                >
                                                                    <span className="condition-icon">
                                                                        {modelPassed ? (
                                                                            <svg viewBox="0 0 24 24" fill="none" stroke="var(--color-success)" strokeWidth="2.5" width="18" height="18">
                                                                                <polyline points="20 6 9 17 4 12" />
                                                                            </svg>
                                                                        ) : (
                                                                            <svg viewBox="0 0 24 24" fill="none" stroke="var(--color-error)" strokeWidth="2.5" width="18" height="18">
                                                                                <line x1="18" y1="6" x2="6" y2="18" />
                                                                                <line x1="6" y1="6" x2="18" y2="18" />
                                                                            </svg>
                                                                        )}
                                                                    </span>
                                                                    <span className="condition-name">Model Compatible</span>
                                                                    {modelDetail && (
                                                                        <span className="condition-detail">{modelDetail}</span>
                                                                    )}
                                                                </div>
                                                            </div>
                                                        );
                                                    })()
                                                )}
                                            </div>
                                        )}

                                        <div className="profile-card-actions">
                                            <button
                                                className="btn btn-secondary btn-sm"
                                                onClick={() => handleCheckReadiness(profile.id)}
                                                disabled={rs?.loading}
                                            >
                                                {rs?.loading ? (
                                                    <>
                                                        <div className="spinner" style={{ width: 14, height: 14, borderWidth: 2 }} />
                                                        Checking...
                                                    </>
                                                ) : (
                                                    'Check Readiness'
                                                )}
                                            </button>
                                            {!isActive ? (
                                                <button
                                                    className="btn btn-primary btn-sm"
                                                    onClick={() => handleActivate(profile.id)}
                                                    disabled={profile.readiness_status !== 'ready'}
                                                    title={profile.readiness_status !== 'ready' ? 'Profile must pass readiness check before activation' : undefined}
                                                >
                                                    Activate
                                                </button>
                                            ) : (
                                                <button
                                                    className="btn btn-secondary btn-sm"
                                                    onClick={() => handleDeactivate(profile.id)}
                                                >
                                                    Deactivate
                                                </button>
                                            )}
                                            <button
                                                className="btn btn-secondary btn-sm"
                                                onClick={() => openEditModal(profile)}
                                            >
                                                Edit
                                            </button>
                                            <button
                                                className="btn btn-danger btn-sm"
                                                onClick={() => setDeleteConfirm(profile.id)}
                                            >
                                                Delete
                                            </button>
                                        </div>
                                    </div>
                                );
                            })}
                        </div>
                    ) : (
                        !loading && (
                            <div className="empty-state">
                                <svg
                                    viewBox="0 0 24 24"
                                    fill="none"
                                    stroke="currentColor"
                                    strokeWidth="1.5"
                                >
                                    <rect x="2" y="3" width="20" height="14" rx="2" ry="2" />
                                    <line x1="8" y1="21" x2="16" y2="21" />
                                    <line x1="12" y1="17" x2="12" y2="21" />
                                    <circle cx="12" cy="8" r="2" />
                                    <path d="M7 12h10" />
                                </svg>
                                <h3 style={{ marginBottom: 'var(--space-2)', color: 'var(--color-text-secondary)' }}>
                                    No provider profiles configured
                                </h3>
                                <p>
                                    Add a provider profile to manage models and check readiness for this tenant.
                                </p>
                            </div>
                        )
                    )}

                    {listWarnings.length > 0 && (
                        <div style={{
                            marginTop: 'var(--space-6)',
                            padding: 'var(--space-4)',
                            background: 'rgba(245, 158, 11, 0.08)',
                            border: '1px solid rgba(245, 158, 11, 0.2)',
                            borderRadius: 'var(--radius-lg)',
                        }}>
                            {listWarnings.map((w, i) => (
                                <div key={i} style={{ fontSize: 'var(--text-sm)', color: 'var(--color-warning)' }}>
                                    ⚠ {w}
                                </div>
                            ))}
                        </div>
                    )}
                </>
            )}

            {modalOpen && (
                <div className="modal-overlay" onClick={closeModal}>
                    <div className="modal" onClick={(e) => e.stopPropagation()}>
                        <div className="modal-header">
                            <h3>{modalMode === 'create' ? 'Add Provider Profile' : 'Edit Provider Profile'}</h3>
                            <button className="modal-close" onClick={closeModal}>
                                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" width="18" height="18">
                                    <line x1="18" y1="6" x2="6" y2="18" />
                                    <line x1="6" y1="6" x2="18" y2="18" />
                                </svg>
                            </button>
                        </div>

                        {formError && (
                            <div className="error-banner" style={{ marginBottom: 'var(--space-4)' }}>
                                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" width="18" height="18">
                                    <circle cx="12" cy="12" r="10" />
                                    <line x1="12" y1="8" x2="12" y2="12" />
                                    <line x1="12" y1="16" x2="12.01" y2="16" />
                                </svg>
                                <span>{formError}</span>
                            </div>
                        )}

                        {modalMode === 'create' && (
                            <div className="form-group">
                                <label className="form-label">Provider Kind</label>
                                <select
                                    className="form-select"
                                    value={form.provider_kind}
                                    onChange={(e) => setForm(prev => ({
                                        ...prev,
                                        provider_kind: e.target.value as ProviderKind,
                                    }))}
                                >
                                    <option value="llm">LLM</option>
                                    <option value="embedding">Embedding</option>
                                    <option value="reranker">Reranker</option>
                                    <option value="ocr">OCR</option>
                                </select>
                            </div>
                        )}

                        {modalMode === 'edit' && (
                            <div style={{
                                display: 'flex',
                                alignItems: 'center',
                                gap: 'var(--space-2)',
                                marginBottom: 'var(--space-4)',
                                padding: 'var(--space-3) var(--space-4)',
                                background: 'var(--color-bg-tertiary)',
                                borderRadius: 'var(--radius-md)',
                                fontSize: 'var(--text-sm)',
                            }}>
                                <span style={{ color: 'var(--color-text-tertiary)' }}>Provider Kind:</span>
                                <span className={`kind-badge kind-badge-${form.provider_kind}`}>
                                    {form.provider_kind}
                                </span>
                            </div>
                        )}

                        <div className="form-group">
                            <label className="form-label">Provider Type</label>
                            <select
                                className="form-select"
                                value={form.provider_type}
                                onChange={(e) => {
                                    const newType = e.target.value as LlmProviderType;
                                    const preset = PRESET_CATALOG[newType];
                                    setForm(prev => ({
                                        ...prev,
                                        provider_type: newType,
                                        base_url: modalMode === 'create' ? preset.default_base_url : prev.base_url,
                                        model: modalMode === 'create' ? preset.default_model : prev.model,
                                    }));
                                }}
                                disabled={modalMode === 'edit'}
                            >
                                {(Object.keys(PRESET_CATALOG) as LlmProviderType[]).map(type => (
                                    <option key={type} value={type}>
                                        {PRESET_CATALOG[type].display_name}
                                    </option>
                                ))}
                            </select>
                        </div>

                        {modalMode === 'edit' && (
                            <p style={{ fontSize: 'var(--text-xs)', color: 'var(--color-text-tertiary)', marginTop: '-0.5rem', marginBottom: 'var(--space-4)' }}>
                                Provider type cannot be changed after creation.
                            </p>
                        )}

                        <div className="form-group">
                            <label className="form-label">Display Name</label>
                            <input
                                className="form-input"
                                type="text"
                                value={form.display_name}
                                onChange={(e) => setForm(prev => ({ ...prev, display_name: e.target.value }))}
                                placeholder="e.g. Production OpenAI"
                            />
                        </div>

                        <div className="form-group">
                            <label className="form-label">Base URL</label>
                            <input
                                className="form-input"
                                type="text"
                                value={form.base_url}
                                onChange={(e) => setForm(prev => ({ ...prev, base_url: e.target.value }))}
                                placeholder="https://api.openai.com/v1"
                            />
                        </div>

                        <div className="form-group">
                            <label className="form-label">Model</label>
                            <input
                                className="form-input"
                                type="text"
                                value={form.model}
                                onChange={(e) => setForm(prev => ({ ...prev, model: e.target.value }))}
                                placeholder="gpt-4.1-mini"
                            />
                        </div>

                        <div className="form-group">
                            <label className="form-label">API Key</label>
                            <input
                                className="form-input"
                                type="password"
                                value={form.api_key}
                                onChange={(e) => setForm(prev => ({ ...prev, api_key: e.target.value }))}
                                placeholder={modalMode === 'edit' ? 'Leave blank to keep current key' : 'Enter API key'}
                                autoComplete="off"
                            />
                        </div>

                        {/* Embedding-specific fields */}
                        {form.provider_kind === 'embedding' && (
                            <>
                                <div className="form-group">
                                    <label className="form-label">Dimensions</label>
                                    <input
                                        className="form-input"
                                        type="number"
                                        min={256}
                                        max={4096}
                                        step={128}
                                        value={form.dimensions}
                                        onChange={(e) => setForm(prev => ({ ...prev, dimensions: Number(e.target.value) }))}
                                        placeholder="1024"
                                        data-testid="field-dimensions"
                                    />
                                </div>
                                <div className="form-group">
                                    <label className="form-label">Task Query</label>
                                    <input
                                        className="form-input"
                                        type="text"
                                        value={form.task_query}
                                        onChange={(e) => setForm(prev => ({ ...prev, task_query: e.target.value }))}
                                        placeholder="retrieval.query"
                                        data-testid="field-task-query"
                                    />
                                </div>
                                <div className="form-group">
                                    <label className="form-label">Task Passage</label>
                                    <input
                                        className="form-input"
                                        type="text"
                                        value={form.task_passage}
                                        onChange={(e) => setForm(prev => ({ ...prev, task_passage: e.target.value }))}
                                        placeholder="retrieval.passage"
                                        data-testid="field-task-passage"
                                    />
                                </div>
                            </>
                        )}

                        {/* Reranker-specific fields */}
                        {form.provider_kind === 'reranker' && (
                            <div className="form-group">
                                <label className="form-label">Top N</label>
                                <input
                                    className="form-input"
                                    type="number"
                                    min={1}
                                    max={100}
                                    value={form.top_n}
                                    onChange={(e) => setForm(prev => ({ ...prev, top_n: Number(e.target.value) }))}
                                    placeholder="10"
                                    data-testid="field-top-n"
                                />
                            </div>
                        )}

                        {modalMode === 'edit' && (
                            <div className="form-group">
                                <label className="form-checkbox">
                                    <input
                                        type="checkbox"
                                        checked={form.clear_api_key}
                                        onChange={(e) => setForm(prev => ({
                                            ...prev,
                                            clear_api_key: e.target.checked,
                                            api_key: e.target.checked ? '' : prev.api_key,
                                        }))}
                                    />
                                    <span className="form-checkbox-label">Clear existing API key</span>
                                </label>
                            </div>
                        )}

                        <div className="modal-footer">
                            <button className="btn btn-secondary" onClick={closeModal} disabled={saving}>
                                Cancel
                            </button>
                            <button className="btn btn-primary" onClick={handleSubmit} disabled={saving}>
                                {saving ? (
                                    <>
                                        <div className="spinner" style={{ width: 16, height: 16, borderWidth: 2 }} />
                                        Saving...
                                    </>
                                ) : modalMode === 'create' ? (
                                    'Create Profile'
                                ) : (
                                    'Save Changes'
                                )}
                            </button>
                        </div>
                    </div>
                </div>
            )}

            {deleteConfirm && (
                <div className="modal-overlay" onClick={() => setDeleteConfirm(null)}>
                    <div className="modal" onClick={(e) => e.stopPropagation()}>
                        <div className="modal-header">
                            <h3>Delete Profile</h3>
                            <button className="modal-close" onClick={() => setDeleteConfirm(null)}>
                                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" width="18" height="18">
                                    <line x1="18" y1="6" x2="6" y2="18" />
                                    <line x1="6" y1="6" x2="18" y2="18" />
                                </svg>
                            </button>
                        </div>
                        <p style={{ marginBottom: 'var(--space-4)' }}>
                            Are you sure you want to delete this provider profile? This will deactivate it and remove
                            it from the active list. Deleted profiles can be restored by an administrator.
                        </p>
                        <div className="modal-footer">
                            <button className="btn btn-secondary" onClick={() => setDeleteConfirm(null)}>
                                Cancel
                            </button>
                            <button
                                className="btn btn-danger"
                                onClick={() => handleDelete(deleteConfirm)}
                            >
                                Delete Profile
                            </button>
                        </div>
                    </div>
                </div>
            )}
        </div>
    );
}
