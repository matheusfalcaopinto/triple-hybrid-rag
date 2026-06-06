import { useCallback, useState } from 'react';

import { fetchApi } from '../hooks/useApi';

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

// ── Result rendering helpers ─────────────────────────────────────────────────

function formatJsonPretty(data: unknown): string {
    if (data === null || data === undefined) return 'null';
    try {
        return JSON.stringify(data, null, 2);
    } catch {
        return String(data);
    }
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
                    {Object.entries(data as Record<string, unknown>).map(([key, value]) => (
                        <div key={key} className="analytics-result-field">
                            <span className="analytics-result-field-key">{formatLabel(key)}</span>
                            <span className="analytics-result-field-value">
                                {typeof value === 'number'
                                    ? Number.isInteger(value)
                                        ? String(value)
                                        : value.toFixed(6)
                                    : String(value ?? '—')}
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
                                    {Object.entries(item as Record<string, unknown>).map(([k, v]) => (
                                        <div key={k} className="analytics-result-field">
                                            <span className="analytics-result-field-key">{formatLabel(k)}</span>
                                            <span className="analytics-result-field-value">
                                                {typeof v === 'number'
                                                    ? Number.isInteger(v)
                                                        ? String(v)
                                                        : v.toFixed(6)
                                                    : String(v ?? '—')}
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
            {Object.entries(data).map(([key, value]) => (
                <ResultBlock key={key} title={formatLabel(key)} data={value} />
            ))}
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

function parseNumberList(raw: string): number[] {
    return raw
        .split(',')
        .map((s) => s.trim())
        .filter((s) => s.length > 0)
        .map(Number)
        .filter((n) => !Number.isNaN(n));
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
        .filter((line) => line.includes('->'))
        .map((line) => {
            const parts = line.split('->').map((s) => s.trim());
            return { source: parts[0], target: parts[1] };
        });
}

// ── ENGINE DEFINITIONS ───────────────────────────────────────────────────────

const engines: AnalyticsEngine[] = [
    {
        id: 'monte-carlo',
        label: 'Monte Carlo Simulation',
        group: 'Simulation',
        description: 'Geometric Brownian motion simulation for asset path modeling with confidence intervals.',
        endpoint: '/analytics/monte-carlo',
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
            initial_value: parseFloat(f.initial_value) || 1.0,
            drift: parseFloat(f.drift) || 0.05,
            volatility: parseFloat(f.volatility) || 0.2,
            time_horizon: parseFloat(f.time_horizon) || 1.0,
            steps: parseInt(f.steps, 10) || 252,
            path_count: parseInt(f.path_count, 10) || 1000,
            seed: parseInt(f.seed, 10) || 42,
            confidence_level: parseFloat(f.confidence_level) || 0.95,
            histogram_bins: parseInt(f.histogram_bins, 10) || 50,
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
        endpoint: '/analytics/causal',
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
            const nodes: unknown[] = [];
            try { nodes.push(...JSON.parse(f.nodes_json)); } catch { /* use empty */ }
            const evidence: Record<string, unknown> = {};
            try { Object.assign(evidence, JSON.parse(f.evidence)); } catch { /* use empty */ }
            const interventions: Record<string, unknown> = {};
            try { Object.assign(interventions, JSON.parse(f.interventions)); } catch { /* use empty */ }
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
        endpoint: '/analytics/centrality',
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
            damping: parseFloat(f.damping) || 0.85,
            max_iterations: parseInt(f.max_iterations, 10) || 100,
            tolerance: parseFloat(f.tolerance) || 0.0001,
            infection_probability: parseFloat(f.infection_probability) || 0.3,
            recovery_probability: parseFloat(f.recovery_probability) || 0.1,
            initial_infected_count: parseInt(f.initial_infected_count, 10) || 1,
            sir_max_steps: parseInt(f.sir_max_steps, 10) || 50,
            seed: parseInt(f.seed, 10) || 42,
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
        endpoint: '/analytics/tail-risk',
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
            samples: parseNumberList(f.samples),
            threshold: parseFloat(f.threshold) || 2.0,
            return_periods: parseNumberList(f.return_periods),
            min_exceedances: parseInt(f.min_exceedances, 10) || 3,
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
        endpoint: '/analytics/regime',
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
            series: parseNumberList(f.series),
            stay_probability: parseFloat(f.stay_probability) || 0.95,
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
        endpoint: '/analytics/info-metrics',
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
            if (f.reference_distribution.trim()) {
                try {
                    params.reference_distribution = JSON.parse(f.reference_distribution);
                } catch { /* ignore */ }
            }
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
        id: 'time-series',
        label: 'Time Series (VAR)',
        group: 'Time Series',
        description: 'Vector Autoregression modeling with Granger causality tests, impulse response, and forecasting.',
        endpoint: '/analytics/time-series',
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
            let series: Record<string, number[]> = {};
            try { series = JSON.parse(f.series_json); } catch { /* use empty */ }
            return {
                series,
                lag_order: parseInt(f.lag_order, 10) || 2,
                forecast_steps: parseInt(f.forecast_steps, 10) || 5,
                impulse_steps: parseInt(f.impulse_steps, 10) || 10,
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
        endpoint: '/analytics/copula',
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
            left_samples: parseNumberList(f.left_samples),
            right_samples: parseNumberList(f.right_samples),
            family: f.family,
            tail: f.tail,
            quantile: parseFloat(f.quantile) || 0.95,
            rolling_window: parseInt(f.rolling_window, 10) || 5,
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
        id: 'game-theory',
        label: 'Game Theory',
        group: 'Strategy',
        description: 'Nash equilibrium computation for two-player normal-form games using payoff matrices.',
        endpoint: '/analytics/game-theory',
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
        buildParams: (f) => {
            let row: number[][] = [[3, 0], [5, 1]];
            let col: number[][] = [[3, 5], [0, 1]];
            try { row = JSON.parse(f.payoff_matrix_row); } catch { /* use default */ }
            try { col = JSON.parse(f.payoff_matrix_col); } catch { /* use default */ }
            return {
                payoff_matrix_row: row,
                payoff_matrix_col: col,
            };
        },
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
    const [activeEngineId, setActiveEngineId] = useState<string>(engines[0].id);
    const [formState, setFormState] = useState<Record<string, Record<string, string>>>(() => {
        const initial: Record<string, Record<string, string>> = {};
        for (const engine of engines) {
            initial[engine.id] = { ...engine.defaultParams };
        }
        return initial;
    });
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState<string | null>(null);
    const [results, setResults] = useState<unknown | null>(null);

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

    const handleRun = useCallback(async () => {
        setLoading(true);
        setError(null);
        setResults(null);

        try {
            const params = activeEngine.buildParams(activeFormState);
            const data = await fetchApi<unknown>(activeEngine.endpoint, {
                method: 'POST',
                body: JSON.stringify(params),
            });
            setResults(data);
        } catch (err) {
            const message = err instanceof Error ? err.message : 'Analysis failed';
            setError(message);
        } finally {
            setLoading(false);
        }
    }, [activeEngine, activeFormState]);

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
                </aside>

                <main className="analytics-main">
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
                </main>
            </div>
        </div>
    );
}
