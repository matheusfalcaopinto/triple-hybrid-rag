import { useCallback, useMemo, useState } from 'react';

import { useTenant } from '../context/useTenant';
import { fetchApi } from '../hooks/useApi';

interface IngestionSetup {
    sourceType: string;
    fileTypes: string[];
    chunkSize: number;
    chunkOverlap: number;
}

interface EmbeddingConfig {
    embedProvider: string;
    embedModel: string;
    embedDimensions: number;
    taskType: string;
}

interface GraphConfig {
    graphEnabled: boolean;
    entityExtractionModel: string;
    maxEntities: number;
}

interface RetrievalStrategy {
    lexicalWeight: number;
    semanticWeight: number;
    graphWeight: number;
    topK: number;
    fusionMethod: string;
}

interface RerankingOptions {
    rerankEnabled: boolean;
    rerankProvider: string;
    mmrDiversity: number;
    maxResults: number;
}

interface WizardData {
    ingestion: IngestionSetup;
    embedding: EmbeddingConfig;
    graph: GraphConfig;
    retrieval: RetrievalStrategy;
    reranking: RerankingOptions;
}

interface WizardDeployResponse {
    deployment_id: string;
    status: string;
    applied_keys: string[];
    warnings: string[];
    audit_record: {
        deployment_id: string;
        tenant_id: string;
        actor: string;
        source: string;
        applied_keys: string[];
        created_at: string;
        env_mutated: boolean;
        external_services_started: boolean;
    };
}

const INITIAL_DATA: WizardData = {
    ingestion: { sourceType: '', fileTypes: [], chunkSize: 512, chunkOverlap: 64 },
    embedding: { embedProvider: '', embedModel: '', embedDimensions: 1024, taskType: 'retrieval.passage' },
    graph: { graphEnabled: false, entityExtractionModel: '', maxEntities: 100 },
    retrieval: { lexicalWeight: 0.7, semanticWeight: 0.8, graphWeight: 1.0, topK: 10, fusionMethod: 'rrf' },
    reranking: { rerankEnabled: false, rerankProvider: '', mmrDiversity: 0.7, maxResults: 10 },
};

const STEPS = [
    { title: 'Ingestion Setup', description: 'Configure document sources and chunking parameters' },
    { title: 'Embedding Config', description: 'Choose embedding provider, model, and dimensions' },
    { title: 'Graph Config', description: 'Enable knowledge graph extraction and entity settings' },
    { title: 'Retrieval Strategy', description: 'Set channel weights, fusion, and result counts' },
    { title: 'Reranking Options', description: 'Configure reranking provider and diversity' },
    { title: 'Review & Deploy', description: 'Review all settings and deploy configuration' },
] as const;

const TOTAL_STEPS = STEPS.length;

function isIngestionValid(data: IngestionSetup): boolean {
    return data.sourceType !== '' && data.chunkSize > 0;
}

function isEmbeddingValid(data: EmbeddingConfig): boolean {
    return data.embedProvider !== '' && data.embedDimensions > 0;
}

function isGraphValid(data: GraphConfig): boolean {
    if (!data.graphEnabled) return true;
    return data.maxEntities > 0;
}

function isRetrievalValid(data: RetrievalStrategy): boolean {
    return data.topK > 0 && data.fusionMethod !== '';
}

function isRerankingValid(data: RerankingOptions): boolean {
    if (!data.rerankEnabled) return true;
    return data.rerankProvider !== '';
}

function isStepValid(stepIndex: number, data: WizardData): boolean {
    switch (stepIndex) {
        case 0: return isIngestionValid(data.ingestion);
        case 1: return isEmbeddingValid(data.embedding);
        case 2: return isGraphValid(data.graph);
        case 3: return isRetrievalValid(data.retrieval);
        case 4: return isRerankingValid(data.reranking);
        default: return true; 
    }
}

export function WizardFlow() {
    const { tenantId, subjectId } = useTenant();
    const [currentStep, setCurrentStep] = useState(0);
    const [data, setData] = useState<WizardData>(INITIAL_DATA);
    const [deployed, setDeployed] = useState(false);
    const [deploying, setDeploying] = useState(false);
    const [deployError, setDeployError] = useState<string | null>(null);
    const [deployResult, setDeployResult] = useState<WizardDeployResponse | null>(null);

    const stepValid = useMemo(() => isStepValid(currentStep, data), [currentStep, data]);

    const isFirstStep = currentStep === 0;
    const isLastStep = currentStep === TOTAL_STEPS - 1;

    const goNext = useCallback(() => {
        if (isLastStep) return;
        setCurrentStep(prev => Math.min(prev + 1, TOTAL_STEPS - 1));
    }, [isLastStep]);

    const goBack = useCallback(() => {
        if (isFirstStep) return;
        setCurrentStep(prev => Math.max(prev - 1, 0));
    }, [isFirstStep]);

    const goToStep = useCallback((step: number) => {
        setCurrentStep(step);
    }, []);

    const updateIngestion = useCallback((patch: Partial<IngestionSetup>) => {
        setData(prev => ({ ...prev, ingestion: { ...prev.ingestion, ...patch } }));
    }, []);

    const updateEmbedding = useCallback((patch: Partial<EmbeddingConfig>) => {
        setData(prev => ({ ...prev, embedding: { ...prev.embedding, ...patch } }));
    }, []);

    const updateGraph = useCallback((patch: Partial<GraphConfig>) => {
        setData(prev => ({ ...prev, graph: { ...prev.graph, ...patch } }));
    }, []);

    const updateRetrieval = useCallback((patch: Partial<RetrievalStrategy>) => {
        setData(prev => ({ ...prev, retrieval: { ...prev.retrieval, ...patch } }));
    }, []);

    const updateReranking = useCallback((patch: Partial<RerankingOptions>) => {
        setData(prev => ({ ...prev, reranking: { ...prev.reranking, ...patch } }));
    }, []);

    const handleDeploy = useCallback(async () => {
        const invalidStep = Array.from({ length: TOTAL_STEPS - 1 }, (_, idx) => idx)
            .find(step => !isStepValid(step, data));
        if (invalidStep !== undefined) {
            setDeployError(`Step ${invalidStep + 1} is incomplete. Review required fields before deploy.`);
            setDeployed(false);
            return;
        }

        setDeploying(true);
        setDeployError(null);
        setDeployResult(null);
        setDeployed(false);
        try {
            const result = await fetchApi<WizardDeployResponse>('/v1/wizard/deploy', {
                method: 'POST',
                headers: {
                    'X-Tenant-ID': tenantId,
                    'X-Subject-ID': subjectId,
                },
                body: JSON.stringify(data),
            });
            setDeployResult(result);
            setDeployed(true);
        } catch (err) {
            const message = err instanceof Error ? err.message : 'Wizard deploy failed';
            setDeployError(message);
            setDeployed(false);
        } finally {
            setDeploying(false);
        }
    }, [data, tenantId, subjectId]);

    const handleStartOver = useCallback(() => {
        setData(INITIAL_DATA);
        setCurrentStep(0);
        setDeployed(false);
        setDeploying(false);
        setDeployError(null);
        setDeployResult(null);
    }, []);


    const renderStepIndicator = () => (
        <nav className="wizard-stepper" aria-label="Wizard step indicator">
            {STEPS.map((step, idx) => {
                const isActive = idx === currentStep;
                const isCompleted = idx < currentStep;
                const isClickable = idx <= currentStep;
                let className = 'wizard-step';
                if (isActive) className += ' wizard-step-active';
                if (isCompleted) className += ' wizard-step-completed';
                if (!isClickable) className += ' wizard-step-disabled';
                return (
                    <div className="wizard-step-wrapper" key={step.title}>
                        <button
                            type="button"
                            className={className}
                            onClick={() => isClickable && goToStep(idx)}
                            disabled={!isClickable}
                            aria-current={isActive ? 'step' : undefined}
                            aria-label={`Step ${idx + 1}: ${step.title}`}
                        >
                            {isCompleted ? (
                                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" className="wizard-step-check">
                                    <title>Completed</title>
                                    <polyline points="20 6 9 17 4 12" />
                                </svg>
                            ) : (
                                idx + 1
                            )}
                        </button>
                        {idx < TOTAL_STEPS - 1 && <div className={`wizard-step-connector ${isCompleted ? 'wizard-step-connector-done' : ''}`} />}
                    </div>
                );
            })}
        </nav>
    );

    const renderStepHeader = () => (
        <div className="wizard-step-header">
            <div className="wizard-step-badge">Step {currentStep + 1} of {TOTAL_STEPS}</div>
            <h2>{STEPS[currentStep].title}</h2>
            <p>{STEPS[currentStep].description}</p>
        </div>
    );


    const renderStep1 = () => (
        <div className="wizard-form-grid">
            <label className="form-group">
                <span className="form-label">Source Type *</span>
                <select
                    className="form-input"
                    value={data.ingestion.sourceType}
                    onChange={e => updateIngestion({ sourceType: e.target.value })}
                >
                    <option value="">Select source type...</option>
                    <option value="file">Single File</option>
                    <option value="directory">Directory</option>
                    <option value="api">API Endpoint</option>
                    <option value="rss">RSS Feed</option>
                </select>
            </label>
            <div className="form-group">
                <span className="form-label">Supported File Types</span>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 'var(--space-2)', marginTop: 'var(--space-2)' }}>
                    {['pdf', 'docx', 'txt', 'csv', 'md', 'json'].map(ft => (
                        <label key={ft} className="toggle" style={{ marginBottom: 0 }}>
                            <input
                                type="checkbox"
                                className="toggle-input"
                                checked={data.ingestion.fileTypes.includes(ft)}
                                onChange={e => {
                                    const next = e.target.checked
                                        ? [...data.ingestion.fileTypes, ft]
                                        : data.ingestion.fileTypes.filter(f => f !== ft);
                                    updateIngestion({ fileTypes: next });
                                }}
                            />
                            <span className="toggle-slider" />
                            <span className="toggle-label">{ft.toUpperCase()}</span>
                        </label>
                    ))}
                </div>
            </div>
            <label className="form-group">
                <span className="form-label">Chunk Size (tokens)</span>
                <input
                    className="form-input"
                    type="number"
                    min={64}
                    max={4096}
                    value={data.ingestion.chunkSize}
                    onChange={e => updateIngestion({ chunkSize: Number(e.target.value) || 512 })}
                />
            </label>
            <label className="form-group">
                <span className="form-label">Chunk Overlap (tokens)</span>
                <input
                    className="form-input"
                    type="number"
                    min={0}
                    max={1024}
                    value={data.ingestion.chunkOverlap}
                    onChange={e => updateIngestion({ chunkOverlap: Number(e.target.value) || 0 })}
                />
            </label>
        </div>
    );

    const renderStep2 = () => (
        <div className="wizard-form-grid">
            <label className="form-group">
                <span className="form-label">Embedding Provider *</span>
                <select
                    className="form-input"
                    value={data.embedding.embedProvider}
                    onChange={e => updateEmbedding({ embedProvider: e.target.value })}
                >
                    <option value="">Select provider...</option>
                    <option value="jina">Jina AI (Cloud)</option>
                    <option value="local">Qwen3-VL (Local)</option>
                    <option value="openai">OpenAI</option>
                    <option value="ollama">Ollama</option>
                </select>
            </label>
            <label className="form-group">
                <span className="form-label">Model Name</span>
                <input
                    className="form-input"
                    type="text"
                    placeholder="e.g. jina-embeddings-v4"
                    value={data.embedding.embedModel}
                    onChange={e => updateEmbedding({ embedModel: e.target.value })}
                />
            </label>
            <label className="form-group">
                <span className="form-label">Embedding Dimensions *</span>
                <select
                    className="form-input"
                    value={data.embedding.embedDimensions}
                    onChange={e => updateEmbedding({ embedDimensions: Number(e.target.value) })}
                >
                    <option value={1024}>1024 (Matryoshka truncated)</option>
                    <option value={2048}>2048 (Full)</option>
                    <option value={768}>768</option>
                    <option value={512}>512</option>
                    <option value={384}>384</option>
                </select>
            </label>
            <label className="form-group">
                <span className="form-label">Task Type</span>
                <select
                    className="form-input"
                    value={data.embedding.taskType}
                    onChange={e => updateEmbedding({ taskType: e.target.value })}
                >
                    <option value="retrieval.passage">retrieval.passage</option>
                    <option value="retrieval.query">retrieval.query</option>
                    <option value="text-matching">text-matching</option>
                </select>
            </label>
        </div>
    );

    const renderStep3 = () => (
        <div className="wizard-form-grid">
            <label className="form-group">
                <span className="form-label">Knowledge Graph</span>
                <div className="toggle" style={{ marginTop: 'var(--space-2)' }}>
                    <input
                        type="checkbox"
                        className="toggle-input"
                        checked={data.graph.graphEnabled}
                        onChange={e => updateGraph({ graphEnabled: e.target.checked })}
                    />
                    <span className="toggle-slider" />
                    <span className="toggle-label">{data.graph.graphEnabled ? 'Enabled' : 'Disabled'}</span>
                </div>
            </label>
            {data.graph.graphEnabled && (
                <>
                    <label className="form-group">
                        <span className="form-label">Entity Extraction Model</span>
                        <input
                            className="form-input"
                            type="text"
                            placeholder="e.g. gpt-4o-mini"
                            value={data.graph.entityExtractionModel}
                            onChange={e => updateGraph({ entityExtractionModel: e.target.value })}
                        />
                    </label>
                    <label className="form-group">
                        <span className="form-label">Max Entities per Document *</span>
                        <input
                            className="form-input"
                            type="number"
                            min={1}
                            max={10000}
                            value={data.graph.maxEntities}
                            onChange={e => updateGraph({ maxEntities: Number(e.target.value) || 100 })}
                        />
                    </label>
                </>
            )}
        </div>
    );

    const renderStep4 = () => (
        <div className="wizard-form-grid">
            <label className="form-group">
                <span className="form-label">Lexical Weight</span>
                <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-3)' }}>
                    <input
                        className="slider"
                        type="range"
                        min={0}
                        max={2}
                        step={0.1}
                        value={data.retrieval.lexicalWeight}
                        onChange={e => updateRetrieval({ lexicalWeight: Number(e.target.value) })}
                        style={{ flex: 1 }}
                    />
                    <span style={{ width: '40px', textAlign: 'right', fontFamily: 'var(--font-mono)', fontSize: 'var(--text-sm)' }}>
                        {data.retrieval.lexicalWeight.toFixed(1)}
                    </span>
                </div>
            </label>
            <label className="form-group">
                <span className="form-label">Semantic Weight</span>
                <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-3)' }}>
                    <input
                        className="slider"
                        type="range"
                        min={0}
                        max={2}
                        step={0.1}
                        value={data.retrieval.semanticWeight}
                        onChange={e => updateRetrieval({ semanticWeight: Number(e.target.value) })}
                        style={{ flex: 1 }}
                    />
                    <span style={{ width: '40px', textAlign: 'right', fontFamily: 'var(--font-mono)', fontSize: 'var(--text-sm)' }}>
                        {data.retrieval.semanticWeight.toFixed(1)}
                    </span>
                </div>
            </label>
            <label className="form-group">
                <span className="form-label">Graph Weight</span>
                <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-3)' }}>
                    <input
                        className="slider"
                        type="range"
                        min={0}
                        max={2}
                        step={0.1}
                        value={data.retrieval.graphWeight}
                        onChange={e => updateRetrieval({ graphWeight: Number(e.target.value) })}
                        style={{ flex: 1 }}
                    />
                    <span style={{ width: '40px', textAlign: 'right', fontFamily: 'var(--font-mono)', fontSize: 'var(--text-sm)' }}>
                        {data.retrieval.graphWeight.toFixed(1)}
                    </span>
                </div>
            </label>
            <label className="form-group">
                <span className="form-label">Top-K Results *</span>
                <input
                    className="form-input"
                    type="number"
                    min={1}
                    max={100}
                    value={data.retrieval.topK}
                    onChange={e => updateRetrieval({ topK: Number(e.target.value) || 10 })}
                />
            </label>
            <label className="form-group">
                <span className="form-label">Fusion Method *</span>
                <select
                    className="form-input"
                    value={data.retrieval.fusionMethod}
                    onChange={e => updateRetrieval({ fusionMethod: e.target.value })}
                >
                    <option value="rrf">Reciprocal Rank Fusion (RRF)</option>
                    <option value="weighted">Weighted Score Fusion</option>
                    <option value="adaptive">Adaptive Fusion</option>
                </select>
            </label>
        </div>
    );

    const renderStep5 = () => (
        <div className="wizard-form-grid">
            <label className="form-group">
                <span className="form-label">Reranking</span>
                <div className="toggle" style={{ marginTop: 'var(--space-2)' }}>
                    <input
                        type="checkbox"
                        className="toggle-input"
                        checked={data.reranking.rerankEnabled}
                        onChange={e => updateReranking({ rerankEnabled: e.target.checked })}
                    />
                    <span className="toggle-slider" />
                    <span className="toggle-label">{data.reranking.rerankEnabled ? 'Enabled' : 'Disabled'}</span>
                </div>
            </label>
            {data.reranking.rerankEnabled && (
                <>
                    <label className="form-group">
                        <span className="form-label">Reranking Provider *</span>
                        <select
                            className="form-input"
                            value={data.reranking.rerankProvider}
                            onChange={e => updateReranking({ rerankProvider: e.target.value })}
                        >
                            <option value="">Select provider...</option>
                            <option value="jina">Jina Reranker v3</option>
                            <option value="local">Local Cross-Encoder</option>
                            <option value="openai">OpenAI</option>
                            <option value="cohere">Cohere</option>
                        </select>
                    </label>
                    <label className="form-group">
                        <span className="form-label">MMR Diversity (lambda)</span>
                        <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-3)' }}>
                            <input
                                className="slider"
                                type="range"
                                min={0}
                                max={1}
                                step={0.05}
                                value={data.reranking.mmrDiversity}
                                onChange={e => updateReranking({ mmrDiversity: Number(e.target.value) })}
                                style={{ flex: 1 }}
                            />
                            <span style={{ width: '40px', textAlign: 'right', fontFamily: 'var(--font-mono)', fontSize: 'var(--text-sm)' }}>
                                {data.reranking.mmrDiversity.toFixed(2)}
                            </span>
                </div>
            </label>
            <label className="form-group">
                        <span className="form-label">Max Results After Rerank</span>
                        <input
                            className="form-input"
                            type="number"
                            min={1}
                            max={50}
                            value={data.reranking.maxResults}
                            onChange={e => updateReranking({ maxResults: Number(e.target.value) || 10 })}
                        />
                    </label>
                </>
            )}
        </div>
    );

    const renderConfigSummary = () => (
        <div className="wizard-summary">
            <div className="wizard-summary-section">
                <h4>Ingestion Setup</h4>
                <div className="wizard-summary-grid">
                    <div className="wizard-summary-item">
                        <span className="wizard-summary-label">Source Type</span>
                        <span className="wizard-summary-value">{data.ingestion.sourceType || '—'}</span>
                    </div>
                    <div className="wizard-summary-item">
                        <span className="wizard-summary-label">File Types</span>
                        <span className="wizard-summary-value">{data.ingestion.fileTypes.length > 0 ? data.ingestion.fileTypes.join(', ') : '—'}</span>
                    </div>
                    <div className="wizard-summary-item">
                        <span className="wizard-summary-label">Chunk Size</span>
                        <span className="wizard-summary-value">{data.ingestion.chunkSize} tokens</span>
                    </div>
                    <div className="wizard-summary-item">
                        <span className="wizard-summary-label">Chunk Overlap</span>
                        <span className="wizard-summary-value">{data.ingestion.chunkOverlap} tokens</span>
                    </div>
                </div>
            </div>
            <div className="wizard-summary-section">
                <h4>Embedding Configuration</h4>
                <div className="wizard-summary-grid">
                    <div className="wizard-summary-item">
                        <span className="wizard-summary-label">Provider</span>
                        <span className="wizard-summary-value">{data.embedding.embedProvider || '—'}</span>
                    </div>
                    <div className="wizard-summary-item">
                        <span className="wizard-summary-label">Model</span>
                        <span className="wizard-summary-value">{data.embedding.embedModel || '—'}</span>
                    </div>
                    <div className="wizard-summary-item">
                        <span className="wizard-summary-label">Dimensions</span>
                        <span className="wizard-summary-value">{data.embedding.embedDimensions}d</span>
                    </div>
                    <div className="wizard-summary-item">
                        <span className="wizard-summary-label">Task Type</span>
                        <span className="wizard-summary-value">{data.embedding.taskType}</span>
                    </div>
                </div>
            </div>
            <div className="wizard-summary-section">
                <h4>Graph Configuration</h4>
                <div className="wizard-summary-grid">
                    <div className="wizard-summary-item">
                        <span className="wizard-summary-label">Graph Enabled</span>
                        <span className={`badge ${data.graph.graphEnabled ? 'badge-success' : 'badge-warning'}`}>
                            {data.graph.graphEnabled ? 'Yes' : 'No'}
                        </span>
                    </div>
                    {data.graph.graphEnabled && (
                        <>
                            <div className="wizard-summary-item">
                                <span className="wizard-summary-label">Extraction Model</span>
                                <span className="wizard-summary-value">{data.graph.entityExtractionModel || '—'}</span>
                            </div>
                            <div className="wizard-summary-item">
                                <span className="wizard-summary-label">Max Entities</span>
                                <span className="wizard-summary-value">{data.graph.maxEntities}</span>
                            </div>
                        </>
                    )}
                </div>
            </div>
            <div className="wizard-summary-section">
                <h4>Retrieval Strategy</h4>
                <div className="wizard-summary-grid">
                    <div className="wizard-summary-item">
                        <span className="wizard-summary-label">Lexical Weight</span>
                        <span className="wizard-summary-value">{data.retrieval.lexicalWeight.toFixed(1)}</span>
                    </div>
                    <div className="wizard-summary-item">
                        <span className="wizard-summary-label">Semantic Weight</span>
                        <span className="wizard-summary-value">{data.retrieval.semanticWeight.toFixed(1)}</span>
                    </div>
                    <div className="wizard-summary-item">
                        <span className="wizard-summary-label">Graph Weight</span>
                        <span className="wizard-summary-value">{data.retrieval.graphWeight.toFixed(1)}</span>
                    </div>
                    <div className="wizard-summary-item">
                        <span className="wizard-summary-label">Top-K</span>
                        <span className="wizard-summary-value">{data.retrieval.topK}</span>
                    </div>
                    <div className="wizard-summary-item">
                        <span className="wizard-summary-label">Fusion Method</span>
                        <span className="wizard-summary-value">{data.retrieval.fusionMethod.toUpperCase()}</span>
                    </div>
                </div>
            </div>
            <div className="wizard-summary-section">
                <h4>Reranking Options</h4>
                <div className="wizard-summary-grid">
                    <div className="wizard-summary-item">
                        <span className="wizard-summary-label">Rerank Enabled</span>
                        <span className={`badge ${data.reranking.rerankEnabled ? 'badge-success' : 'badge-warning'}`}>
                            {data.reranking.rerankEnabled ? 'Yes' : 'No'}
                        </span>
                    </div>
                    {data.reranking.rerankEnabled && (
                        <>
                            <div className="wizard-summary-item">
                                <span className="wizard-summary-label">Provider</span>
                                <span className="wizard-summary-value">{data.reranking.rerankProvider || '—'}</span>
                            </div>
                            <div className="wizard-summary-item">
                                <span className="wizard-summary-label">MMR Lambda</span>
                                <span className="wizard-summary-value">{data.reranking.mmrDiversity.toFixed(2)}</span>
                            </div>
                            <div className="wizard-summary-item">
                                <span className="wizard-summary-label">Max Results</span>
                                <span className="wizard-summary-value">{data.reranking.maxResults}</span>
                            </div>
                        </>
                    )}
                </div>
            </div>
        </div>
    );


    if (deployed && deployResult) {
        return (
            <div className="animate-fadeIn">
                <div className="page-header">
                    <h2>Pipeline Wizard</h2>
                    <p>Multi-step pipeline configuration</p>
                </div>
                <div className="card" style={{ textAlign: 'center', padding: 'var(--space-12)' }}>
                    <div style={{ marginBottom: 'var(--space-6)' }}>
                        <svg viewBox="0 0 24 24" fill="none" stroke="var(--color-success)" strokeWidth="2" style={{ width: '64px', height: '64px', margin: '0 auto var(--space-4)' }}>
                            <title>Success</title>
                            <path d="M22 11.08V12a10 10 0 1 1-5.93-9.14" />
                            <polyline points="22 4 12 14.01 9 11.01" />
                        </svg>
                        <h2 style={{ marginBottom: 'var(--space-2)' }}>Configuration Deployed</h2>
                        <p style={{ color: 'var(--color-text-secondary)', marginBottom: 'var(--space-4)' }}>
                            Runtime dashboard draft applied as {deployResult.deployment_id}.
                        </p>
                        <div className="wizard-summary" style={{ textAlign: 'left', marginTop: 'var(--space-6)' }}>
                            <div className="wizard-summary-section">
                                <h4>Applied Runtime Keys</h4>
                                <p style={{ fontSize: 'var(--text-sm)', marginBottom: 'var(--space-3)' }}>
                                    {deployResult.applied_keys.join(', ')}
                                </p>
                                <span className="badge badge-success">{deployResult.status}</span>
                            </div>
                            {deployResult.warnings.length > 0 && (
                                <div className="wizard-summary-section">
                                    <h4>Warnings</h4>
                                    {deployResult.warnings.map(warning => (
                                        <p key={warning} style={{ fontSize: 'var(--text-sm)', marginBottom: 'var(--space-2)' }}>
                                            {warning}
                                        </p>
                                    ))}
                                </div>
                            )}
                        </div>
                    </div>
                    <button type="button" className="btn btn-primary" onClick={handleStartOver}>
                        Start New Configuration
                    </button>
                </div>
            </div>
        );
    }


    return (
        <div className="animate-fadeIn">
            <div className="page-header">
                <h2>Pipeline Wizard</h2>
                <p>Multi-step pipeline configuration</p>
            </div>

            <div className="card" style={{ marginBottom: 'var(--space-6)' }}>
                {renderStepIndicator()}
            </div>

            <div className="card">
                {renderStepHeader()}

                <div className="wizard-step-content">
                    {currentStep === 0 && renderStep1()}
                    {currentStep === 1 && renderStep2()}
                    {currentStep === 2 && renderStep3()}
                    {currentStep === 3 && renderStep4()}
                    {currentStep === 4 && renderStep5()}
                    {currentStep === 5 && renderConfigSummary()}
                </div>

                <div className="wizard-actions">
                    <div>
                        {!isFirstStep && (
                            <button type="button" className="btn btn-secondary" onClick={goBack}>
                                ← Back
                            </button>
                        )}
                    </div>
                    <div style={{ display: 'flex', gap: 'var(--space-3)' }}>
                        {!isLastStep ? (
                            <button
                                type="button"
                                className="btn btn-primary"
                                onClick={goNext}
                                disabled={!stepValid}
                            >
                                Next →
                            </button>
                        ) : (
                            <button
                                type="button"
                                className="btn btn-primary"
                                onClick={handleDeploy}
                                disabled={deploying}
                            >
                                {deploying ? 'Deploying...' : 'Deploy Configuration'}
                            </button>
                        )}
                    </div>
                </div>
                {deployError && (
                    <div className="config-alert config-alert-error" style={{ marginTop: 'var(--space-4)' }}>
                        Deploy failed: {deployError}
                    </div>
                )}
            </div>
        </div>
    );
}
