import { useCallback, useEffect, useRef, useState } from 'react';

import { fetchApi } from '../hooks/useApi';
import { tenantRequestHeaders } from '../hooks/apiUtils';
import { useTenant } from '../context/useTenant';

// ── Analytics Engine Definitions ─────────────────────────────────────────────

interface AnalyticsEngine {
    id: string;
    label: string;
    group: string;
    description: string;
    endpoint: string;
    icon: React.ReactNode;
    defaultParams: Record<string, string>;
    buildParams: (formState: Record<string, string>) => Record<string, unknown>;
    renderForm: (
        params: Record<string, string>,
        onChange: (key: string, value: string) => void,
    ) => React.ReactNode;
    renderResults: (data: unknown, title: string) => React.ReactNode;
}

interface AnalyticsRunSummary {
    run_id: string;
    function_name: string;
    function_version: string;
    status: string;
    persisted: boolean;
    created_at: string;
    completed_at?: string | null;
    error?: string | null;
}

interface AnalyticsRunsResponse {
    tenant_id: string;
    runs: AnalyticsRunSummary[];
}

interface AnalyticsRunDetailResponse {
    tenant_id: string;
    analytics_run: AnalyticsRunSummary;
    inputs: Record<string, unknown>;
    response: unknown;
    metadata: Record<string, unknown>;
    created_at: string;
    completed_at?: string | null;
    error?: string | null;
}

// ── Result rendering helpers ─────────────────────────────────────────────────

function resultEntries(data: Record<string, unknown>): [string, unknown][] {
    return Object.entries(data).sort(([left], [right]) => left.localeCompare(right));
}

function formatJsonPretty(data: unknown): string {
    if (data === null || data === undefined) return 'null';
    try {
        return JSON.stringify(data, (_key, value: unknown) => (
            value && typeof value === 'object' && !Array.isArray(value)
                ? Object.fromEntries(resultEntries(value as Record<string, unknown>))
                : value
        ), 2);
    } catch {
        return String(data);
    }
}

function formatResultValue(value: unknown): string {
    if (typeof value === 'number') return Number.isInteger(value) ? String(value) : value.toFixed(6);
    if (value !== null && typeof value === 'object') return formatJsonPretty(value);
    return String(value ?? '—');
}

function ResultBlock({ title, data }: { title: string; data: unknown }): React.ReactNode {
    if (data === null || data === undefined) return null;
    const isObject = typeof data === 'object' && !Array.isArray(data);
    const isArray = Array.isArray(data);

    return (
        <div className="analytics-result-block">
            <h4 className="analytics-result-block-title">{title}</h4>
            {isObject && !isArray ? (
                <div className="analytics-result-grid">
                    {resultEntries(data as Record<string, unknown>).map(([key, value]) => (
                        <div key={key} className="analytics-result-field">
                            <span className="analytics-result-field-key">{formatLabel(key)}</span>
                            <span className="analytics-result-field-value">
                                {formatResultValue(value)}
                            </span>
                        </div>
                    ))}
                </div>
            ) : isArray ? (
                <div className="analytics-result-list">
                    {(data as unknown[]).map((item, idx) => (
                        // biome-ignore lint/suspicious/noArrayIndexKey: items are dynamic results with no stable IDs
                        <div key={`list-item-${idx}`} className="analytics-result-list-item">
                            {typeof item === 'object' && item !== null ? (
                                <div className="analytics-result-grid">
                                    {resultEntries(item as Record<string, unknown>).map(([k, v]) => (
                                        <div key={k} className="analytics-result-field">
                                            <span className="analytics-result-field-key">{formatLabel(k)}</span>
                                            <span className="analytics-result-field-value">
                                                {formatResultValue(v)}
                                            </span>
                                        </div>
                                    ))}
                                </div>
                            ) : (
                                <span className="analytics-result-field-value">{String(item)}</span>
                            )}
                        </div>
                    ))}
                </div>
            ) : (
                <pre className="analytics-result-json">{formatJsonPretty(data)}</pre>
            )}
        </div>
    );
}

function GenericResultDisplay({ data }: { data: Record<string, unknown> }) {
    if (!data || Object.keys(data).length === 0) {
        return <div className="analytics-empty-results">No structured results returned.</div>;
    }

    return (
        <div className="analytics-results-container">
            {resultEntries(data).map(([key, value]) => (
                <ResultBlock key={key} title={formatLabel(key)} data={value} />
            ))}
        </div>
    );
}

function analyticsResultPayload(data: unknown): Record<string, unknown> {
    if (!data || typeof data !== 'object' || Array.isArray(data)) return {};
    const record = data as Record<string, unknown>;
    if (record.result && typeof record.result === 'object' && !Array.isArray(record.result)) {
        return { ...record.result as Record<string, unknown>, analytics_run: record.analytics_run };
    }
    return record;
}

function BrierCalibrationResults({ data }: { data: unknown }) {
    const payload = analyticsResultPayload(data);
    const biasSystem = payload.bias_system && typeof payload.bias_system === 'object' && !Array.isArray(payload.bias_system)
        ? payload.bias_system as Record<string, unknown>
        : null;
    const reports = Array.isArray(biasSystem?.reports) ? biasSystem.reports as Record<string, unknown>[] : [];
    const references = Array.isArray(payload.prediction_references) ? payload.prediction_references : [];
    const visiblePayload = Object.fromEntries(
        Object.entries(payload).filter(([key]) => key !== 'bias_system' && key !== 'prediction_references'),
    );

    return (
        <div className="analytics-results-container">
            {biasSystem && (
                <ResultBlock title="Bias System" data={{
                    algorithm_version: biasSystem.algorithm_version,
                    reference_provenance: 'caller provided; not independently verified by this run',
                    prediction_records: biasSystem.prediction_records,
                    historical_records: biasSystem.historical_records,
                }} />
            )}
            {reports.length > 0 && (
                <div className="analytics-result-block">
                    <h4 className="analytics-result-block-title">Bias System Reports</h4>
                    <div className="analytics-result-list">
                        {reports.map((report) => (
                            <div key={String(report.agent_id)} className="analytics-result-list-item">
                                <div className="analytics-result-grid">
                                    <div className="analytics-result-field">
                                        <span className="analytics-result-field-key">Agent</span>
                                        <span className="analytics-result-field-value">{String(report.agent_id ?? 'unknown')}</span>
                                    </div>
                                    <div className="analytics-result-field">
                                        <span className="analytics-result-field-key">Brier</span>
                                        <span className="analytics-result-field-value">{formatResultValue(report.brier)}</span>
                                    </div>
                                    <div className="analytics-result-field">
                                        <span className="analytics-result-field-key">Shown</span>
                                        <span className="analytics-result-field-value">{String(report.shown ?? '—')}</span>
                                    </div>
                                    <div className="analytics-result-field">
                                        <span className="analytics-result-field-key">Contrarian</span>
                                        <span className="analytics-result-field-value">{String(report.contrarian ?? false)}</span>
                                    </div>
                                    <div className="analytics-result-field">
                                        <span className="analytics-result-field-key">Weights</span>
                                        <span className="analytics-result-field-value">{formatJsonPretty(report.weights ?? {})}</span>
                                    </div>
                                </div>
                            </div>
                        ))}
                    </div>
                </div>
            )}
            {references.length > 0 && (
                <ResultBlock title="Prediction References (Caller Provided)" data={references} />
            )}
            <GenericResultDisplay data={visiblePayload} />
        </div>
    );
}

function formatLabel(key: string): string {
    return key
        .replace(/_/g, ' ')
        .replace(/\b\w/g, (c) => c.toUpperCase());
}

// ── Engine-specific form field and parameter builders ────────────────────────

function textField(
    key: string,
    label: string,
    value: string,
    onChange: (k: string, v: string) => void,
    placeholder?: string,
    type = 'text',
) {
    return (
        <div className="form-group" key={key}>
            <label className="form-label" htmlFor={`af-${key}`}>{label}</label>
            <input
                id={`af-${key}`}
                type={type}
                className="form-input"
                value={value}
                onChange={(e) => onChange(key, e.target.value)}
                placeholder={placeholder}
            />
        </div>
    );
}

function textareaField(
    key: string,
    label: string,
    value: string,
    onChange: (k: string, v: string) => void,
    rows = 4,
) {
    return (
        <div className="form-group" key={key}>
            <label className="form-label" htmlFor={`af-${key}`}>{label}</label>
            <textarea
                id={`af-${key}`}
                className="form-input"
                value={value}
                onChange={(e) => onChange(key, e.target.value)}
                rows={rows}
                style={{ resize: 'vertical', minHeight: '60px' }}
            />
        </div>
    );
}

function selectField(
    key: string,
    label: string,
    value: string,
    onChange: (k: string, v: string) => void,
    options: { value: string; label: string }[],
) {
    return (
        <div className="form-group" key={key}>
            <label className="form-label" htmlFor={`af-${key}`}>{label}</label>
            <select
                id={`af-${key}`}
                className="form-input"
                value={value}
                onChange={(e) => onChange(key, e.target.value)}
            >
                {options.map((opt) => (
                    <option key={opt.value} value={opt.value}>{opt.label}</option>
                ))}
            </select>
        </div>
    );
}

// ── JSON array/number parsing helpers ────────────────────────────────────────

function parseNumberList(raw: string, label = 'Number list'): number[] {
    return parseStrictNumberList(raw, label);
}

function parseStrictNumber(raw: string, label: string): number {
    const trimmed = raw.trim();
    if (!trimmed) {
        throw new Error(`${label} must be a valid number.`);
    }
    const value = Number(trimmed);
    if (!Number.isFinite(value)) {
        throw new Error(`${label} must be a valid number.`);
    }
    return value;
}

function parseStrictInteger(raw: string, label: string): number {
    const value = parseStrictNumber(raw, label);
    if (!Number.isInteger(value)) {
        throw new Error(`${label} must be a valid integer.`);
    }
    return value;
}

function parseStrictNumberList(raw: string, label: string): number[] {
    const tokens = raw.split(',').map((s) => s.trim());
    if (tokens.length === 0 || tokens.every((token) => token.length === 0)) {
        throw new Error(`${label} must contain at least one number.`);
    }
    return tokens.map((token) => {
        if (!token) {
            throw new Error(`${label} contains an empty value.`);
        }
        const value = Number(token);
        if (!Number.isFinite(value)) {
            throw new Error(`${label} contains an invalid number: ${token}.`);
        }
        return value;
    });
}

function parseBinaryOutcomeList(raw: string): number[] {
    return parseStrictNumberList(raw, 'Outcomes').map((value) => {
        if (value !== 0 && value !== 1) {
            throw new Error(`Outcomes must contain only 0 or 1 values. Invalid token: ${value}.`);
        }
        return value;
    });
}

function parseStrList(raw: string): string[] {
    return raw
        .split(',')
        .map((s) => s.trim())
        .filter((s) => s.length > 0);
}

function parseEdgeList(raw: string): { source: string; target: string }[] {
    return raw
        .split('\n')
        .map((line) => line.trim())
        .filter((line) => line.length > 0)
        .map((line) => {
            const parts = line.split('->').map((s) => s.trim());
            if (parts.length !== 2 || !parts[0] || !parts[1]) {
                throw new Error(`Edges contains an invalid edge: ${line}. Use source->target.`);
            }
            return { source: parts[0], target: parts[1] };
        });
}

function parseJsonField<T>(raw: string, fallback: T, label = 'JSON field'): T {
    const trimmed = raw.trim();
    if (!trimmed) return fallback;
    try {
        return JSON.parse(trimmed) as T;
    } catch {
        throw new Error(`${label} must be valid JSON.`);
    }
}

function parseJsonArrayField(raw: string, label: string): unknown[] {
    if (!raw.trim()) {
        throw new Error(`${label} is required.`);
    }
    const value = parseJsonField<unknown>(raw, undefined, label);
    if (!Array.isArray(value)) {
        throw new Error(`${label} must be a JSON array.`);
    }
    return value;
}

function parseJsonObjectField(raw: string, label: string, fallback: Record<string, unknown> = {}): Record<string, unknown> {
    const value = parseJsonField<unknown>(raw, fallback, label);
    if (!value || typeof value !== 'object' || Array.isArray(value)) {
        throw new Error(`${label} must be a JSON object.`);
    }
    return value as Record<string, unknown>;
}

function parseNumberMatrixField(raw: string, label: string): number[][] {
    const value = parseJsonArrayField(raw, label);
    if (!value.every((row) => Array.isArray(row) && row.every((item) => typeof item === 'number' && Number.isFinite(item)))) {
        throw new Error(`${label} must be a JSON array of number arrays.`);
    }
    return value as number[][];
}

function parseOptionalJsonObject(raw: string, label = 'JSON field'): Record<string, unknown> | undefined {
    if (!raw.trim()) return undefined;
    return parseJsonObjectField(raw, label);
}

function parseBoolean(raw: string): boolean {
    return raw === 'true';
}

// ── ENGINE DEFINITIONS ───────────────────────────────────────────────────────

const engines: AnalyticsEngine[] = [
    {
        id: 'monte-carlo',
        label: 'Monte Carlo Simulation',
        group: 'Simulation',
        description: 'Geometric Brownian motion simulation for asset path modeling with confidence intervals.',
        endpoint: '/v1/analytics/monte-carlo',
        icon: (
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <title>Analytics engine</title>
                <polyline points="22 12 18 12 15 21 9 3 6 12 2 12" />
            </svg>
        ),
        defaultParams: {
            initial_value: '1.0',
            drift: '0.05',
            volatility: '0.2',
            time_horizon: '1.0',
            steps: '252',
            path_count: '1000',
            seed: '42',
            confidence_level: '0.95',
            histogram_bins: '50',
        },
        buildParams: (f) => ({
            initial_value: parseStrictNumber(f.initial_value, 'Initial Value'),
            drift: parseStrictNumber(f.drift, 'Drift (μ)'),
            volatility: parseStrictNumber(f.volatility, 'Volatility (σ)'),
            time_horizon: parseStrictNumber(f.time_horizon, 'Time Horizon'),
            steps: parseStrictInteger(f.steps, 'Steps'),
            path_count: parseStrictInteger(f.path_count, 'Path Count'),
            seed: parseStrictInteger(f.seed, 'Seed'),
            confidence_level: parseStrictNumber(f.confidence_level, 'Confidence Level'),
            histogram_bins: parseStrictInteger(f.histogram_bins, 'Histogram Bins'),
        }),
        renderForm: (p, onChange) => (
            <>
                {textField('initial_value', 'Initial Value', p.initial_value, onChange, '1.0')}
                {textField('drift', 'Drift (μ)', p.drift, onChange, '0.05')}
                {textField('volatility', 'Volatility (σ)', p.volatility, onChange, '0.2')}
                {textField('time_horizon', 'Time Horizon (years)', p.time_horizon, onChange, '1.0')}
                {textField('steps', 'Steps', p.steps, onChange, '252')}
                {textField('path_count', 'Path Count', p.path_count, onChange, '1000')}
                {textField('seed', 'Seed', p.seed, onChange, '42')}
                {textField('confidence_level', 'Confidence Level', p.confidence_level, onChange, '0.95')}
                {textField('histogram_bins', 'Histogram Bins', p.histogram_bins, onChange, '50')}
            </>
        ),
        renderResults: (data) => <GenericResultDisplay data={data as Record<string, unknown>} />,
    },
    {
        id: 'causal',
        label: 'Causal Analysis',
        group: 'Inference',
        description: 'Bayesian network causal inference with interventions and adjustment sets.',
        endpoint: '/v1/analytics/causal',
        icon: (
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <title>Analytics engine</title>
                <circle cx="18" cy="5" r="3" />
                <circle cx="6" cy="12" r="3" />
                <circle cx="18" cy="19" r="3" />
                <line x1="8.59" y1="13.51" x2="15.42" y2="17.49" />
                <line x1="15.41" y1="6.51" x2="8.59" y2="10.49" />
            </svg>
        ),
        defaultParams: {
            nodes_json: JSON.stringify([
                { name: 'Smoking', states: ['Yes', 'No'], parents: [], cpt: { '': { Yes: 0.3, No: 0.7 } } },
                {
                    name: 'Cancer',
                    states: ['Yes', 'No'],
                    parents: ['Smoking'],
                    cpt: {
                        Yes: { Yes: 0.1, No: 0.9 },
                        No: { Yes: 0.01, No: 0.99 },
                    },
                },
            ]),
            query: 'P(Cancer | Smoking=Yes)',
            evidence: '{}',
            interventions: '{}',
            treatment: '',
            outcome: '',
            adjustment_set: '',
        },
        buildParams: (f) => {
            const nodes = parseJsonArrayField(f.nodes_json, 'Nodes');
            const evidence = parseJsonObjectField(f.evidence, 'Evidence');
            const interventions = parseJsonObjectField(f.interventions, 'Interventions');
            return {
                nodes,
                query: f.query,
                evidence,
                interventions,
                treatment: f.treatment || undefined,
                outcome: f.outcome || undefined,
                adjustment_set: parseStrList(f.adjustment_set),
            };
        },
        renderForm: (p, onChange) => (
            <>
                {textareaField('nodes_json', 'Nodes (JSON)', p.nodes_json, onChange, 6)}
                {textField('query', 'Query', p.query, onChange, 'P(Cancer | Smoking=Yes)')}
                {textareaField('evidence', 'Evidence (JSON object)', p.evidence, onChange, 2)}
                {textareaField('interventions', 'Interventions (JSON object)', p.interventions, onChange, 2)}
                {textField('treatment', 'Treatment (optional)', p.treatment, onChange, 'Smoking')}
                {textField('outcome', 'Outcome (optional)', p.outcome, onChange, 'Cancer')}
                {textField('adjustment_set', 'Adjustment Set (comma-separated)', p.adjustment_set, onChange, '')}
            </>
        ),
        renderResults: (data) => <GenericResultDisplay data={data as Record<string, unknown>} />,
    },
    {
        id: 'centrality',
        label: 'Network Centrality',
        group: 'Graph',
        description: 'PageRank centrality, betweenness, closeness, eigenvector centrality, plus SIR epidemic simulation on network graphs.',
        endpoint: '/v1/analytics/centrality',
        icon: (
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <title>Analytics engine</title>
                <circle cx="12" cy="12" r="10" />
                <circle cx="12" cy="5" r="2" />
                <circle cx="5" cy="19" r="2" />
                <circle cx="19" cy="19" r="2" />
                <line x1="12" y1="7" x2="5" y2="17" />
                <line x1="12" y1="7" x2="19" y2="17" />
                <line x1="5" y1="17" x2="19" y2="17" />
            </svg>
        ),
        defaultParams: {
            nodes: 'A, B, C, D, E',
            edges: 'A->B\nA->C\nB->D\nC->D\nC->E\nD->E',
            directed: 'true',
            damping: '0.85',
            max_iterations: '100',
            tolerance: '0.0001',
            infection_probability: '0.3',
            recovery_probability: '0.1',
            initial_infected_count: '1',
            sir_max_steps: '50',
            seed: '42',
        },
        buildParams: (f) => ({
            nodes: parseStrList(f.nodes),
            edges: parseEdgeList(f.edges),
            directed: f.directed === 'true',
            damping: parseStrictNumber(f.damping, 'Damping'),
            max_iterations: parseStrictInteger(f.max_iterations, 'Max Iterations'),
            tolerance: parseStrictNumber(f.tolerance, 'Tolerance'),
            infection_probability: parseStrictNumber(f.infection_probability, 'Infection Probability'),
            recovery_probability: parseStrictNumber(f.recovery_probability, 'Recovery Probability'),
            initial_infected_count: parseStrictInteger(f.initial_infected_count, 'Initial Infected Count'),
            sir_max_steps: parseStrictInteger(f.sir_max_steps, 'SIR Max Steps'),
            seed: parseStrictInteger(f.seed, 'Seed'),
        }),
        renderForm: (p, onChange) => (
            <>
                {textField('nodes', 'Nodes (comma-separated)', p.nodes, onChange, 'A, B, C, D, E')}
                {textareaField('edges', 'Edges (one per line: source->target)', p.edges, onChange, 4)}
                {selectField('directed', 'Graph Type', p.directed, onChange, [
                    { value: 'true', label: 'Directed' },
                    { value: 'false', label: 'Undirected' },
                ])}
                {textField('damping', 'PageRank Damping Factor', p.damping, onChange, '0.85')}
                {textField('max_iterations', 'Max Iterations', p.max_iterations, onChange, '100')}
                {textField('tolerance', 'Tolerance', p.tolerance, onChange, '0.0001')}
                {textField('infection_probability', 'SIR: Infection Probability', p.infection_probability, onChange, '0.3')}
                {textField('recovery_probability', 'SIR: Recovery Probability', p.recovery_probability, onChange, '0.1')}
                {textField('initial_infected_count', 'SIR: Initial Infected', p.initial_infected_count, onChange, '1')}
                {textField('sir_max_steps', 'SIR: Max Steps', p.sir_max_steps, onChange, '50')}
                {textField('seed', 'Seed', p.seed, onChange, '42')}
            </>
        ),
        renderResults: (data) => <GenericResultDisplay data={data as Record<string, unknown>} />,
    },
    {
        id: 'tail-risk',
        label: 'Tail Risk (EVT)',
        group: 'Risk',
        description: 'Extreme Value Theory peaks-over-threshold analysis for tail-risk estimation and return levels.',
        endpoint: '/v1/analytics/tail-risk',
        icon: (
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <title>Analytics engine</title>
                <polyline points="4 17 10 11 14 14 20 8" />
                <line x1="4" y1="21" x2="4" y2="17" />
                <line x1="20" y1="21" x2="20" y2="8" />
                <line x1="1" y1="21" x2="23" y2="21" />
            </svg>
        ),
        defaultParams: {
            samples: '-2.1, -1.8, 0.3, 0.5, 1.2, 1.5, 1.8, 2.0, 2.1, 2.4, 2.7, 3.1, 3.5, 3.8, 4.2',
            threshold: '1.5',
            return_periods: '10, 25, 50, 100',
            min_exceedances: '3',
        },
        buildParams: (f) => ({
            samples: parseNumberList(f.samples, 'Samples'),
            threshold: parseStrictNumber(f.threshold, 'Threshold'),
            return_periods: parseNumberList(f.return_periods, 'Return Periods'),
            min_exceedances: parseStrictInteger(f.min_exceedances, 'Min Exceedances'),
        }),
        renderForm: (p, onChange) => (
            <>
                {textareaField('samples', 'Samples (comma-separated numbers)', p.samples, onChange, 3)}
                {textField('threshold', 'Threshold', p.threshold, onChange, '2.0')}
                {textField('return_periods', 'Return Periods (comma-separated)', p.return_periods, onChange, '10, 25, 50, 100')}
                {textField('min_exceedances', 'Min Exceedances', p.min_exceedances, onChange, '3')}
            </>
        ),
        renderResults: (data) => <GenericResultDisplay data={data as Record<string, unknown>} />,
    },
    {
        id: 'regime',
        label: 'Regime Detection',
        group: 'Time Series',
        description: 'Hidden Markov Model-style 3-state regime detection (bull/bear/neutral) from time series data.',
        endpoint: '/v1/analytics/regime',
        icon: (
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <title>Analytics engine</title>
                <polyline points="22 12 18 12 15 21 9 3 6 12 2 12" />
            </svg>
        ),
        defaultParams: {
            series: '0.1, 0.3, 0.2, 0.5, 0.4, 0.8, 0.6, 1.1, 0.9, 1.3, 1.1, -0.2, -0.5, -0.3, 0.1',
            stay_probability: '0.95',
        },
        buildParams: (f) => ({
            series: parseNumberList(f.series, 'Time Series Values'),
            stay_probability: parseStrictNumber(f.stay_probability, 'Stay Probability'),
        }),
        renderForm: (p, onChange) => (
            <>
                {textareaField('series', 'Time Series Values (comma-separated)', p.series, onChange, 4)}
                {textField('stay_probability', 'Stay Probability', p.stay_probability, onChange, '0.95')}
            </>
        ),
        renderResults: (data) => <GenericResultDisplay data={data as Record<string, unknown>} />,
    },
    {
        id: 'info-metrics',
        label: 'Information Theory',
        group: 'Statistics',
        description: 'Entropy, mutual information, KL divergence, and Jensen-Shannon divergence computations.',
        endpoint: '/v1/analytics/info-metrics',
        icon: (
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <title>Analytics engine</title>
                <circle cx="12" cy="12" r="10" />
                <line x1="2" y1="12" x2="22" y2="12" />
                <path d="M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z" />
            </svg>
        ),
        defaultParams: {
            observations: 'A, B, A, C, B, A, A, C, B, A',
            paired_observations: '',
            reference_distribution: '',
        },
        buildParams: (f) => {
            const params: Record<string, unknown> = {
                observations: parseStrList(f.observations),
            };
            const paired = parseStrList(f.paired_observations);
            if (paired.length > 0) params.paired_observations = paired;
            const referenceDistribution = parseOptionalJsonObject(f.reference_distribution, 'Reference Distribution');
            if (referenceDistribution) params.reference_distribution = referenceDistribution;
            return params;
        },
        renderForm: (p, onChange) => (
            <>
                {textareaField('observations', 'Observations (comma-separated labels)', p.observations, onChange, 3)}
                {textareaField('paired_observations', 'Paired Observations (optional, comma-separated)', p.paired_observations, onChange, 2)}
                {textField('reference_distribution', 'Reference Distribution (JSON object, optional)', p.reference_distribution, onChange, '{"A": 0.4, "B": 0.3, "C": 0.3}')}
            </>
        ),
        renderResults: (data) => <GenericResultDisplay data={data as Record<string, unknown>} />,
    },

    {
        id: 'evidence-chain-confidence',
        label: 'Evidence Chain Confidence',
        group: 'Graph',
        description: 'Score an explicit evidence-hop chain with deterministic per-hop decay and audit-ready contributions.',
        endpoint: '/v1/analytics/evidence-chain-confidence',
        icon: (
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <title>Analytics engine</title>
                <path d="M4 12h4l3-6 4 12 3-6h2" />
                <circle cx="4" cy="12" r="2" />
                <circle cx="20" cy="12" r="2" />
            </svg>
        ),
        defaultParams: {
            root_id: 'claim:root',
            target_id: 'evidence:target',
            hops_json: JSON.stringify([
                {
                    source_id: 'claim:root',
                    target_id: 'chunk:1',
                    relation_type: 'supports',
                    confidence: 0.92,
                    evidence_id: 'evidence:1',
                    sequence: 0,
                    metadata: {},
                },
                {
                    source_id: 'chunk:1',
                    target_id: 'evidence:target',
                    relation_type: 'cites',
                    confidence: 0.88,
                    evidence_id: 'evidence:2',
                    sequence: 1,
                    metadata: {},
                },
            ], null, 2),
            per_hop_decay: '0.85',
            empty_chain_confidence: '0',
            chain_id: '',
            metadata_json: '{}',
        },
        buildParams: (f) => ({
            root_id: f.root_id,
            target_id: f.target_id,
            hops: parseJsonField<unknown[]>(f.hops_json, []),
            per_hop_decay: parseStrictNumber(f.per_hop_decay, 'Per-hop Decay'),
            empty_chain_confidence: parseStrictNumber(f.empty_chain_confidence, 'Empty Chain Confidence'),
            chain_id: f.chain_id || undefined,
            metadata: parseOptionalJsonObject(f.metadata_json, 'Metadata') ?? {},
        }),
        renderForm: (p, onChange) => (
            <>
                {textField('root_id', 'Root ID', p.root_id, onChange, 'claim:root')}
                {textField('target_id', 'Target ID', p.target_id, onChange, 'evidence:target')}
                {textareaField('hops_json', 'Evidence Hops (JSON array)', p.hops_json, onChange, 8)}
                {textField('per_hop_decay', 'Per-hop Decay', p.per_hop_decay, onChange, '0.85', 'number')}
                {textField('empty_chain_confidence', 'Empty Chain Confidence', p.empty_chain_confidence, onChange, '0', 'number')}
                {textField('chain_id', 'Chain ID (optional)', p.chain_id, onChange, 'evidence-chain:...')}
                {textareaField('metadata_json', 'Metadata (JSON object)', p.metadata_json, onChange, 3)}
            </>
        ),
        renderResults: (data) => <GenericResultDisplay data={analyticsResultPayload(data)} />,
    },
    {
        id: 'time-series',
        label: 'Time Series (VAR)',
        group: 'Time Series',
        description: 'Vector Autoregression modeling with Granger causality tests, impulse response, and forecasting.',
        endpoint: '/v1/analytics/time-series',
        icon: (
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <title>Analytics engine</title>
                <line x1="4" y1="21" x2="4" y2="14" />
                <line x1="4" y1="10" x2="4" y2="3" />
                <line x1="12" y1="21" x2="12" y2="12" />
                <line x1="12" y1="8" x2="12" y2="3" />
                <line x1="20" y1="21" x2="20" y2="16" />
                <line x1="20" y1="12" x2="20" y2="3" />
                <line x1="1" y1="14" x2="7" y2="14" />
                <line x1="9" y1="8" x2="15" y2="8" />
                <line x1="17" y1="16" x2="23" y2="16" />
            </svg>
        ),
        defaultParams: {
            series_json: JSON.stringify({
                X: [0.1, 0.3, 0.2, 0.5, 0.4, 0.8, 0.6, 1.1, 0.9, 1.3],
                Y: [0.2, 0.1, 0.4, 0.3, 0.6, 0.5, 0.9, 0.7, 1.0, 0.8],
            }),
            lag_order: '2',
            forecast_steps: '5',
            impulse_steps: '10',
            cause_variable: '',
            target_variable: '',
        },
        buildParams: (f) => {
            const series = parseJsonObjectField(f.series_json, 'Series') as Record<string, number[]>;
            return {
                series,
                lag_order: parseStrictInteger(f.lag_order, 'Lag Order'),
                forecast_steps: parseStrictInteger(f.forecast_steps, 'Forecast Steps'),
                impulse_steps: parseStrictInteger(f.impulse_steps, 'Impulse Steps'),
                cause_variable: f.cause_variable || undefined,
                target_variable: f.target_variable || undefined,
            };
        },
        renderForm: (p, onChange) => (
            <>
                {textareaField('series_json', 'Series (JSON object: variable -> number[])', p.series_json, onChange, 5)}
                {textField('lag_order', 'VAR Lag Order', p.lag_order, onChange, '2')}
                {textField('forecast_steps', 'Forecast Steps', p.forecast_steps, onChange, '5')}
                {textField('impulse_steps', 'Impulse Response Steps', p.impulse_steps, onChange, '10')}
                {textField('cause_variable', 'Cause Variable (for Granger test, optional)', p.cause_variable, onChange, 'X')}
                {textField('target_variable', 'Target Variable (for Granger test, optional)', p.target_variable, onChange, 'Y')}
            </>
        ),
        renderResults: (data) => <GenericResultDisplay data={data as Record<string, unknown>} />,
    },
    {
        id: 'copula',
        label: 'Copula Analysis',
        group: 'Risk',
        description: 'Joint tail dependency modeling using Gaussian/Clayton/Gumbel/Frank copulas with rolling window analysis.',
        endpoint: '/v1/analytics/copula',
        icon: (
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <title>Analytics engine</title>
                <ellipse cx="12" cy="12" rx="10" ry="6" transform="rotate(-30 12 12)" />
                <ellipse cx="12" cy="12" rx="6" ry="10" transform="rotate(-30 12 12)" />
            </svg>
        ),
        defaultParams: {
            left_samples: '0.1, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.7, 1.9',
            right_samples: '0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0',
            family: 'gaussian',
            tail: 'upper',
            quantile: '0.95',
            rolling_window: '5',
        },
        buildParams: (f) => ({
            left_samples: parseNumberList(f.left_samples, 'Left Samples'),
            right_samples: parseNumberList(f.right_samples, 'Right Samples'),
            family: f.family,
            tail: f.tail,
            quantile: parseStrictNumber(f.quantile, 'Quantile'),
            rolling_window: parseStrictInteger(f.rolling_window, 'Rolling Window'),
        }),
        renderForm: (p, onChange) => (
            <>
                {textareaField('left_samples', 'Left Samples (comma-separated)', p.left_samples, onChange, 3)}
                {textareaField('right_samples', 'Right Samples (comma-separated)', p.right_samples, onChange, 3)}
                {selectField('family', 'Copula Family', p.family, onChange, [
                    { value: 'gaussian', label: 'Gaussian' },
                    { value: 'clayton', label: 'Clayton' },
                    { value: 'gumbel', label: 'Gumbel' },
                    { value: 'frank', label: 'Frank' },
                ])}
                {selectField('tail', 'Tail', p.tail, onChange, [
                    { value: 'upper', label: 'Upper' },
                    { value: 'lower', label: 'Lower' },
                    { value: 'both', label: 'Both' },
                ])}
                {textField('quantile', 'Quantile', p.quantile, onChange, '0.95')}
                {textField('rolling_window', 'Rolling Window', p.rolling_window, onChange, '5')}
            </>
        ),
        renderResults: (data) => <GenericResultDisplay data={data as Record<string, unknown>} />,
    },

    {
        id: 'brier-calibration',
        label: 'Brier Calibration',
        group: 'Evaluation',
        description: 'Compute per-agent Brier scores, calibration guardrails, correction multipliers, and optional monthly trends.',
        endpoint: '/v1/analytics/brier-calibration',
        icon: (
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <title>Analytics engine</title>
                <path d="M4 19V5" />
                <path d="M4 19h16" />
                <path d="M7 15l3-3 3 2 5-7" />
                <circle cx="10" cy="12" r="1" />
                <circle cx="13" cy="14" r="1" />
                <circle cx="18" cy="7" r="1" />
            </svg>
        ),
        defaultParams: {
            agent_predictions_json: JSON.stringify({
                'agent-a': [0.8, 0.2, 0.7],
                'agent-b': [0.6, 0.4, 0.55],
            }, null, 2),
            outcomes: '1, 0, 1',
            historical_data_json: JSON.stringify({
                '2026-07': { 'agent-a': [0.7, 0.3], 'agent-b': [0.6, 0.4] },
                '2026-08': { 'agent-a': [0.8, 0.2], 'agent-b': [0.65, 0.35] },
            }, null, 2),
            monthly_outcomes_json: JSON.stringify({
                '2026-07': [1, 0],
                '2026-08': [1, 0],
            }, null, 2),
            agent_weights_json: JSON.stringify({ 'agent-a': 0.7, 'agent-b': 0.3 }, null, 2),
            dimension_weights_json: JSON.stringify({ accuracy: { 'agent-a': 0.8, 'agent-b': 0.2 } }, null, 2),
            prediction_dimensions: 'accuracy, evidence_quality, timeliness',
            prediction_references: 'caller-ref-1, caller-ref-2, caller-ref-3',
            guardrail_threshold: '0.2',
            include_monthly_evolution: 'true',
            include_correction_multipliers: 'true',
        },
        buildParams: (f) => {
            const agentPredictions = parseJsonField<Record<string, number[]>>(f.agent_predictions_json, {});
            const outcomes = parseBinaryOutcomeList(f.outcomes);
            for (const [agentId, predictions] of Object.entries(agentPredictions)) {
                if (!Array.isArray(predictions) || predictions.length !== outcomes.length) {
                    throw new Error(`Agent predictions for ${agentId} must match the outcomes length.`);
                }
            }
            return {
                agent_predictions: agentPredictions,
                outcomes,
                historical_data: parseJsonField<Record<string, Record<string, number[]>>>(f.historical_data_json, {}),
                monthly_outcomes: parseJsonField<Record<string, number[]>>(f.monthly_outcomes_json, {}),
                agent_weights: parseJsonField<Record<string, number>>(f.agent_weights_json, {}),
                dimension_weights: parseJsonField<Record<string, Record<string, number>>>(f.dimension_weights_json, {}),
                prediction_dimensions: parseStrList(f.prediction_dimensions),
                prediction_references: parseStrList(f.prediction_references),
                guardrail_threshold: parseStrictNumber(f.guardrail_threshold, 'Guardrail Threshold'),
                include_monthly_evolution: parseBoolean(f.include_monthly_evolution),
                include_correction_multipliers: parseBoolean(f.include_correction_multipliers),
            };
        },
        renderForm: (p, onChange) => (
            <>
                {textareaField('agent_predictions_json', 'Agent Predictions (JSON object)', p.agent_predictions_json, onChange, 6)}
                {textField('outcomes', 'Outcomes (comma-separated 0/1)', p.outcomes, onChange, '1, 0, 1')}
                {textareaField('historical_data_json', 'Historical Data (JSON object)', p.historical_data_json, onChange, 6)}
                {textareaField('monthly_outcomes_json', 'Monthly Outcomes (JSON object)', p.monthly_outcomes_json, onChange, 4)}
                {textareaField('agent_weights_json', 'Agent Weights (JSON object, optional)', p.agent_weights_json, onChange, 3)}
                {textareaField('dimension_weights_json', 'Dimension Weights (JSON object, optional)', p.dimension_weights_json, onChange, 3)}
                {textField('prediction_dimensions', 'Prediction Dimensions (one per outcome, optional)', p.prediction_dimensions, onChange, 'accuracy, evidence_quality, timeliness')}
                {textField('prediction_references', 'Prediction References (caller provided, one per outcome)', p.prediction_references, onChange, 'caller-ref-1, caller-ref-2, caller-ref-3')}
                {textField('guardrail_threshold', 'Guardrail Threshold', p.guardrail_threshold, onChange, '0.2', 'number')}
                {selectField('include_monthly_evolution', 'Include Monthly Evolution', p.include_monthly_evolution, onChange, [
                    { value: 'true', label: 'Yes' },
                    { value: 'false', label: 'No' },
                ])}
                {selectField('include_correction_multipliers', 'Include Correction Multipliers', p.include_correction_multipliers, onChange, [
                    { value: 'true', label: 'Yes' },
                    { value: 'false', label: 'No' },
                ])}
            </>
        ),
        renderResults: (data) => <BrierCalibrationResults data={data} />,
    },
    {
        id: 'game-theory',
        label: 'Game Theory',
        group: 'Strategy',
        description: 'Nash equilibrium computation for two-player normal-form games using payoff matrices.',
        endpoint: '/v1/analytics/game-theory',
        icon: (
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <title>Analytics engine</title>
                <rect x="2" y="3" width="20" height="18" rx="2" />
                <line x1="6" y1="3" x2="6" y2="21" />
                <line x1="10" y1="3" x2="10" y2="21" />
                <line x1="14" y1="3" x2="14" y2="21" />
                <line x1="18" y1="3" x2="18" y2="21" />
                <line x1="2" y1="9" x2="22" y2="9" />
                <line x1="2" y1="15" x2="22" y2="15" />
            </svg>
        ),
        defaultParams: {
            payoff_matrix_row: JSON.stringify([
                [3, 0],
                [5, 1],
            ]),
            payoff_matrix_col: JSON.stringify([
                [3, 5],
                [0, 1],
            ]),
        },
        buildParams: (f) => ({
            payoff_matrix_row: parseNumberMatrixField(f.payoff_matrix_row, 'Payoff Matrix - Row Player'),
            payoff_matrix_col: parseNumberMatrixField(f.payoff_matrix_col, 'Payoff Matrix - Column Player'),
        }),
        renderForm: (p, onChange) => (
            <>
                {textareaField(
                    'payoff_matrix_row',
                    'Payoff Matrix - Row Player (JSON 2D array)',
                    p.payoff_matrix_row,
                    onChange,
                    4,
                )}
                {textareaField(
                    'payoff_matrix_col',
                    'Payoff Matrix - Column Player (JSON 2D array)',
                    p.payoff_matrix_col,
                    onChange,
                    4,
                )}
            </>
        ),
        renderResults: (data) => <GenericResultDisplay data={data as Record<string, unknown>} />,
    },
];

// ── API FETCH ────────────────────────────────────────────────────────────────


// ── MAIN COMPONENT ───────────────────────────────────────────────────────────

export function AnalyticsPanel() {
    const { tenantId } = useTenant();
    const [activeEngineId, setActiveEngineId] = useState<string>(engines[0].id);
    const [formState, setFormState] = useState<Record<string, Record<string, string>>>(() => {
        const initial: Record<string, Record<string, string>> = {};
        for (const engine of engines) {
            initial[engine.id] = { ...engine.defaultParams };
        }
        return initial;
    });
    const [loading, setLoading] = useState(false);
    const [historyLoading, setHistoryLoading] = useState(false);
    const [error, setError] = useState<string | null>(null);
    const [historyError, setHistoryError] = useState<string | null>(null);
    const [results, setResults] = useState<unknown | null>(null);
    const [analyticsRuns, setAnalyticsRuns] = useState<AnalyticsRunSummary[]>([]);
    const requestVersionRef = useRef(0);

    const activeEngine = engines.find((e) => e.id === activeEngineId) ?? engines[0];
    const activeFormState = formState[activeEngineId] ?? activeEngine.defaultParams;

    const handleFormChange = useCallback(
        (key: string, value: string) => {
            setFormState((prev) => ({
                ...prev,
                [activeEngineId]: {
                    ...prev[activeEngineId],
                    [key]: value,
                },
            }));
            setError(null);
        },
        [activeEngineId],
    );

    const loadHistory = useCallback(async (engineId: string, version: number) => {
        setHistoryLoading(true);
        setHistoryError(null);
        try {
            const query = new URLSearchParams({ function_name: engineId, limit: '50' });
            const data = await fetchApi<AnalyticsRunsResponse>(`/v1/analytics/runs?${query.toString()}`, {
                headers: tenantRequestHeaders(tenantId),
            });
            if (requestVersionRef.current === version) {
                setAnalyticsRuns(data.runs ?? []);
            }
        } catch (err) {
            if (requestVersionRef.current === version) {
                setAnalyticsRuns([]);
                setHistoryError(err instanceof Error ? err.message : 'Analytics history failed');
            }
        } finally {
            if (requestVersionRef.current === version) setHistoryLoading(false);
        }
    }, [tenantId]);

    useEffect(() => {
        requestVersionRef.current += 1;
        const version = requestVersionRef.current;
        setResults(null);
        setError(null);
        setHistoryError(null);
        setAnalyticsRuns([]);
        void loadHistory(activeEngineId, version);
    }, [activeEngineId, loadHistory, tenantId]);

    const reopenRun = useCallback(async (runId: string) => {
        const version = requestVersionRef.current;
        setLoading(true);
        setError(null);
        setResults(null);
        try {
            const data = await fetchApi<AnalyticsRunDetailResponse>(`/v1/analytics/runs/${encodeURIComponent(runId)}`, {
                headers: tenantRequestHeaders(tenantId),
            });
            if (requestVersionRef.current === version) {
                if (data.analytics_run.status === 'failed') {
                    throw new Error(data.error || data.analytics_run.error || 'The saved analysis failed.');
                }
                if (!data.response || typeof data.response !== 'object' || Array.isArray(data.response)) {
                    throw new Error('The stored analytics response is not a structured object.');
                }
                setResults({ ...data.response, analytics_run: data.analytics_run });
            }
        } catch (err) {
            if (requestVersionRef.current === version) {
                setError(err instanceof Error ? err.message : 'Analytics run load failed');
            }
        } finally {
            if (requestVersionRef.current === version) setLoading(false);
        }
    }, [tenantId]);

    const handleRun = useCallback(async () => {
        requestVersionRef.current += 1;
        const version = requestVersionRef.current;
        setLoading(true);
        setError(null);
        setResults(null);

        try {
            const params = activeEngine.buildParams(activeFormState);
            const data = await fetchApi<unknown>(activeEngine.endpoint, {
                method: 'POST',
                headers: tenantRequestHeaders(tenantId),
                body: JSON.stringify(params),
            });
            if (requestVersionRef.current === version) {
                setResults(data);
                void loadHistory(activeEngine.id, version);
            }
        } catch (err) {
            if (requestVersionRef.current === version) {
                const message = err instanceof Error ? err.message : 'Analysis failed';
                setError(message);
            }
        } finally {
            if (requestVersionRef.current === version) setLoading(false);
        }
    }, [activeEngine, activeFormState, loadHistory, tenantId]);

    const handleEngineChange = useCallback((engineId: string) => {
        setActiveEngineId(engineId);
        setResults(null);
        setError(null);
    }, []);

    // Group engines by category
    const groups = new Map<string, AnalyticsEngine[]>();
    for (const engine of engines) {
        const existing = groups.get(engine.group);
        if (existing) {
            existing.push(engine);
        } else {
            groups.set(engine.group, [engine]);
        }
    }

    return (
        <div className="analytics-page animate-fadeIn">
            <div className="config-header">
                <div className="config-header-info">
                    <h2>Analytics Dashboard</h2>
                    <p>
                        Run statistical analysis models — Monte Carlo, Bayesian networks,
                        centrality, EVT, regime detection, and more
                    </p>
                </div>
                <div className="config-header-actions">
                    <span className="analytics-engine-count">
                        {engines.length} engines
                    </span>
                </div>
            </div>

            <div className="analytics-layout">
                <aside className="config-sidebar analytics-sidebar">
                    <div className="config-sidebar-header">
                        <span>Engines</span>
                        <span className="config-sidebar-count">{engines.length}</span>
                    </div>
                    <nav className="config-sidebar-nav">
                        {[...groups.entries()].map(([group, groupEngines]) => (
                            <div key={group} className="analytics-sidebar-group">
                                <div className="analytics-sidebar-group-label">{group}</div>
                                {groupEngines.map((engine) => (
                                    <button
                                        type="button"
                                        key={engine.id}
                                        className={`config-sidebar-item ${activeEngineId === engine.id ? 'active' : ''}`}
                                        onClick={() => handleEngineChange(engine.id)}
                                    >
                                        <span className="config-sidebar-item-icon">{engine.icon}</span>
                                        <span className="config-sidebar-item-label">{engine.label}</span>
                                    </button>
                                ))}
                            </div>
                        ))}
                    </nav>
                    <div className="analytics-history" style={{ marginTop: 'var(--space-5)' }}>
                        <div className="config-sidebar-header">
                            <span>Run History</span>
                            <span className="config-sidebar-count">{analyticsRuns.length}</span>
                        </div>
                        {historyLoading && <p className="empty-state">Loading analytics history...</p>}
                        {historyError && <p className="config-alert config-alert-error">{historyError}</p>}
                        {!historyLoading && !historyError && analyticsRuns.length === 0 && (
                            <p className="empty-state">No persisted runs for this engine.</p>
                        )}
                        {analyticsRuns.map((run) => (
                            <button
                                type="button"
                                key={run.run_id}
                                className="config-sidebar-item"
                                onClick={() => reopenRun(run.run_id)}
                                title={run.error || undefined}
                            >
                                <span className="config-sidebar-item-label">{run.run_id}</span>
                                <span className={`badge ${run.status === 'completed' ? 'badge-success' : run.status === 'failed' ? 'badge-error' : 'badge-warning'}`}>{run.status}</span>
                            </button>
                        ))}
                    </div>
                </aside>

                <section className="analytics-main" aria-label="Analytics workspace">
                    <div className="analytics-engine-header">
                        <div className="analytics-engine-title">
                            <span className="config-main-title-icon">{activeEngine.icon}</span>
                            <h3>{activeEngine.label}</h3>
                        </div>
                        <span className="analytics-engine-group-badge">{activeEngine.group}</span>
                    </div>
                    <p className="analytics-engine-desc">{activeEngine.description}</p>

                    {error && (
                        <div className="config-alert config-alert-error" style={{ marginTop: 'var(--space-4)' }}>
                            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                                <title>Error</title>
                                <circle cx="12" cy="12" r="10" />
                                <line x1="15" y1="9" x2="9" y2="15" />
                                <line x1="9" y1="9" x2="15" y2="15" />
                            </svg>
                            {error}
                        </div>
                    )}

                    <div className="analytics-form-section">
                        <h4 className="analytics-section-title">Parameters</h4>
                        <div className="analytics-form-grid">
                            {activeEngine.renderForm(activeFormState, handleFormChange)}
                        </div>
                        <div className="analytics-form-actions">
                            <button
                                type="button"
                                className="config-btn config-btn-primary"
                                onClick={handleRun}
                                disabled={loading}
                            >
                                {loading ? (
                                    <>
                                        <span className="spinner" style={{ width: 14, height: 14 }} />
                                        Running...
                                    </>
                                ) : (
                                    <>
                                        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                                            <title>Run</title>
                                            <polygon points="5 3 19 12 5 21 5 3" />
                                        </svg>
                                        Run Analysis
                                    </>
                                )}
                            </button>
                        </div>
                    </div>

                    {results != null && (
                        <div className="analytics-results-section">
                            <h4 className="analytics-section-title">Results</h4>
                            {loading ? (
                                <div className="config-loading">
                                    <div className="spinner" />
                                    <span>Running analysis...</span>
                                </div>
                            ) : (
                                activeEngine.renderResults(results, activeEngine.label)
                            )}
                        </div>
                    )}

                    {!results && !loading && !error && (
                        <div className="analytics-empty-state">
                            <div className="empty-state">
                                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
                                    <title>Empty state</title>
                                    <path d="M21 21l-6-6m2-5a7 7 0 11-14 0 7 7 0 0114 0z" />
                                </svg>
                                <p>Select an analytics engine, configure parameters, and click Run Analysis.</p>
                            </div>
                        </div>
                    )}
                </section>
            </div>
        </div>
    );
}
