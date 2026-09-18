import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { AnalyticsPanel } from './AnalyticsPanel';
import { fetchApi } from '../hooks/useApi';
import { useTenant } from '../context/useTenant';

vi.mock('../hooks/useApi', () => ({
    fetchApi: vi.fn(),
}));

vi.mock('../context/useTenant', () => ({
    useTenant: vi.fn(() => ({ tenantId: 'tenant-a' })),
}));

const mockFetchApi = vi.mocked(fetchApi);
const mockUseTenant = vi.mocked(useTenant);

async function waitForInitialRunsLoad(): Promise<void> {
    await waitFor(() => expect(mockFetchApi).toHaveBeenCalledWith(
        expect.stringContaining('/v1/analytics/runs?'),
        expect.any(Object),
    ));
    mockFetchApi.mockClear();
}

async function selectEngine(buttonName: string, historyQuery: string): Promise<void> {
    const label = screen.getByText(buttonName);
    const button = label.closest('button');
    expect(button).not.toBeNull();
    fireEvent.click(button as HTMLButtonElement);
    await waitFor(() => expect(mockFetchApi).toHaveBeenCalledWith(
        expect.stringContaining(historyQuery),
        expect.any(Object),
    ));
    mockFetchApi.mockClear();
}

beforeEach(() => {
    mockUseTenant.mockReturnValue({ tenantId: 'tenant-a' } as ReturnType<typeof useTenant>);
    mockFetchApi.mockImplementation(async (endpoint: string) => {
        if (endpoint.startsWith('/v1/analytics/runs')) {
            return { tenant_id: 'tenant-a', runs: [] };
        }
        return { result: { accepted: true } };
    });
});

afterEach(() => {
    cleanup();
    vi.clearAllMocks();
});

describe('AnalyticsPanel durable results', () => {
    it('renders the structured Brier score and diagnostics returned for each agent', async () => {
        mockFetchApi.mockImplementation(async (endpoint: string) => {
            if (endpoint === '/v1/analytics/brier-calibration') {
                return { result: { bias_system: { reports: [{
                    agent_id: 'agent-a', shown: true, contrarian: false, weights: {},
                    brier: { brier_score: 0.0625, prediction_count: 4, correction: 0.15, multiplier: 1.15 },
                }] } } };
            }
            return { tenant_id: 'tenant-a', runs: [] };
        });
        const { container } = render(<AnalyticsPanel />);
        await waitForInitialRunsLoad();
        await selectEngine('Brier Calibration', 'function_name=brier-calibration');
        fireEvent.click(screen.getByRole('button', { name: /Run Analysis/i }));
        await screen.findByRole('heading', { name: 'Bias System Reports' });
        const text = container.querySelector('.analytics-results-section')?.textContent;
        expect(text).toContain('"brier_score": 0.0625');
        expect(text).toContain('"prediction_count": 4');
        expect(text).toContain('"correction": 0.15');
        expect(text).toContain('"multiplier": 1.15');
        expect(text).not.toContain('[object Object]');
    });

    it.each([
        ['evidence-chain-confidence', 'Evidence Chain Confidence'],
        ['brier-calibration', 'Brier Calibration'],
    ])('keeps run metadata visible in %s results and history', async (engine, label) => {
        const run = {
            run_id: `saved-${engine}`, function_name: engine, function_version: 'v1',
            status: 'completed', persisted: true, created_at: '2026-09-15T00:00:00Z',
        };
        const response = { engine, result: { score: 0.75 }, function_version: 'v1' };
        mockFetchApi.mockImplementation(async (endpoint: string) => {
            if (endpoint === `/v1/analytics/${engine}`) return { ...response, analytics_run: run };
            if (endpoint === `/v1/analytics/runs/${run.run_id}`) {
                return { tenant_id: 'tenant-a', analytics_run: run, response };
            }
            return { tenant_id: 'tenant-a', runs: endpoint.includes(`function_name=${engine}`) ? [run] : [] };
        });
        const { container } = render(<AnalyticsPanel />);
        await waitForInitialRunsLoad();
        await selectEngine(label, `function_name=${engine}`);
        fireEvent.click(screen.getByRole('button', { name: /Run Analysis/i }));
        await screen.findByRole('heading', { name: 'Analytics Run' });
        const before = container.querySelector('.analytics-results-section')?.textContent;
        expect(before).toContain(run.run_id);
        expect(before).toContain('v1');
        fireEvent.click(screen.getByRole('button', { name: new RegExp(run.run_id) }));
        await waitFor(() => expect(mockFetchApi).toHaveBeenCalledWith(
            `/v1/analytics/runs/${run.run_id}`, expect.any(Object),
        ));
        await waitFor(() => expect(container.querySelector('.analytics-results-section')?.textContent).toBe(before));
    });

    it('keeps nested values and the run identity visible when reopening reordered history', async () => {
        const run = {
            run_id: 'saved-monte-carlo', function_name: 'monte-carlo', function_version: 'v1',
            status: 'completed', persisted: true, created_at: '2026-09-15T00:00:00Z',
        };
        const response = {
            engine: 'monte-carlo',
            result: { confidence_interval: { lower: 0.125, upper: 0.875 }, samples: [{ value: 0 }, { value: 1 }] },
            inputs: { seed: 0, drift: 0.1 },
            function_version: 'v1',
        };
        const reordered = {
            function_version: 'v1', inputs: { drift: 0.1, seed: 0 },
            result: { samples: [{ value: 0 }, { value: 1 }], confidence_interval: { upper: 0.875, lower: 0.125 } },
            engine: 'monte-carlo',
        };
        mockFetchApi.mockImplementation(async (endpoint: string) => {
            if (endpoint === '/v1/analytics/monte-carlo') return { ...response, analytics_run: run };
            if (endpoint === '/v1/analytics/runs/saved-monte-carlo') {
                return { tenant_id: 'tenant-a', analytics_run: run, response: reordered };
            }
            return { tenant_id: 'tenant-a', runs: [run] };
        });
        const { container } = render(<AnalyticsPanel />);
        await waitForInitialRunsLoad();
        fireEvent.click(screen.getByRole('button', { name: /Run Analysis/i }));
        await screen.findByRole('heading', { name: 'Analytics Run' });
        const before = container.querySelector('.analytics-results-section')?.textContent;
        expect(before).toContain('saved-monte-carlo');
        expect(before).toContain('"lower": 0.125');
        expect(before).toContain('"value": 0');
        expect(before).not.toContain('[object Object]');
        expect(before!.indexOf('"value": 0')).toBeLessThan(before!.indexOf('"value": 1'));

        fireEvent.click(screen.getByRole('button', { name: /saved-monte-carlo/ }));
        await waitFor(() => expect(mockFetchApi).toHaveBeenCalledWith(
            '/v1/analytics/runs/saved-monte-carlo', expect.any(Object),
        ));
        await waitFor(() => expect(container.querySelector('.analytics-results-section')?.textContent).toBe(before));
    });

    it('shows the stored failure reason when a failed run is reopened', async () => {
        const run = {
            run_id: 'failed-monte-carlo', function_name: 'monte-carlo', function_version: 'v1',
            status: 'failed', persisted: true, created_at: '2026-09-15T00:00:00Z',
            error: 'initial_value must be positive',
        };
        mockFetchApi.mockImplementation(async (endpoint: string) => endpoint.includes('/runs/failed-')
            ? { tenant_id: 'tenant-a', analytics_run: run, response: {}, error: run.error }
            : { tenant_id: 'tenant-a', runs: [run] });
        const { container } = render(<AnalyticsPanel />);
        await waitForInitialRunsLoad();
        fireEvent.click(screen.getByRole('button', { name: /failed-monte-carlo/ }));
        expect(await screen.findByText(run.error)).toBeTruthy();
        expect(container.querySelector('.analytics-results-section')).toBeNull();
    });
});

describe('AnalyticsPanel numeric input validation', () => {
    it('rejects invalid Monte Carlo numeric tokens before sending a request', async () => {
        render(<AnalyticsPanel />);
        await waitForInitialRunsLoad();

        fireEvent.change(screen.getByLabelText('Drift (μ)'), { target: { value: 'not-a-number' } });
        fireEvent.click(screen.getByRole('button', { name: /Run Analysis/i }));

        expect(await screen.findByText('Drift (μ) must be a valid number.')).toBeTruthy();
        expect(mockFetchApi).not.toHaveBeenCalled();
    });

    it('preserves legitimate zero values in Monte Carlo payloads', async () => {
        render(<AnalyticsPanel />);
        await waitForInitialRunsLoad();

        fireEvent.change(screen.getByLabelText('Drift (μ)'), { target: { value: '0' } });
        fireEvent.change(screen.getByLabelText('Seed'), { target: { value: '0' } });
        fireEvent.click(screen.getByRole('button', { name: /Run Analysis/i }));

        await waitFor(() => expect(mockFetchApi).toHaveBeenCalledWith(
            '/v1/analytics/monte-carlo',
            expect.objectContaining({
                method: 'POST',
                body: expect.any(String),
            }),
        ));
        const request = mockFetchApi.mock.calls.find(([endpoint]) => endpoint === '/v1/analytics/monte-carlo');
        expect(JSON.parse(String(request?.[1]?.body))).toEqual(expect.objectContaining({
            drift: 0,
            seed: 0,
        }));
    });

    it('rejects fractional integers before submitting centrality parameters', async () => {
        render(<AnalyticsPanel />);
        await waitForInitialRunsLoad();
        await selectEngine('Network Centrality', 'function_name=centrality');

        fireEvent.change(screen.getByLabelText('Max Iterations'), { target: { value: '1.5' } });
        fireEvent.click(screen.getByRole('button', { name: /Run Analysis/i }));

        expect(await screen.findByText('Max Iterations must be a valid integer.')).toBeTruthy();
        expect(mockFetchApi).not.toHaveBeenCalled();
    });

    it('preserves legitimate zero values in a non-Monte Carlo engine payload', async () => {
        render(<AnalyticsPanel />);
        await waitForInitialRunsLoad();
        await selectEngine('Network Centrality', 'function_name=centrality');

        fireEvent.change(screen.getByLabelText('PageRank Damping Factor'), { target: { value: '0' } });
        fireEvent.change(screen.getByLabelText('SIR: Initial Infected'), { target: { value: '0' } });
        fireEvent.change(screen.getByLabelText('Seed'), { target: { value: '0' } });
        fireEvent.click(screen.getByRole('button', { name: /Run Analysis/i }));

        await waitFor(() => expect(mockFetchApi).toHaveBeenCalledWith(
            '/v1/analytics/centrality',
            expect.objectContaining({
                method: 'POST',
                body: expect.any(String),
            }),
        ));
        const request = mockFetchApi.mock.calls.find(([endpoint]) => endpoint === '/v1/analytics/centrality');
        expect(JSON.parse(String(request?.[1]?.body))).toEqual(expect.objectContaining({
            damping: 0,
            initial_infected_count: 0,
            seed: 0,
        }));
    });

    it('rejects Infinity in scalar numeric fields before sending a request', async () => {
        render(<AnalyticsPanel />);
        await waitForInitialRunsLoad();
        await selectEngine('Tail Risk (EVT)', 'function_name=tail-risk');

        fireEvent.change(screen.getByLabelText('Threshold'), { target: { value: 'Infinity' } });
        fireEvent.click(screen.getByRole('button', { name: /Run Analysis/i }));

        expect(await screen.findByText('Threshold must be a valid number.')).toBeTruthy();
        expect(mockFetchApi).not.toHaveBeenCalled();
    });

    it('rejects empty comma-separated numeric tokens', async () => {
        render(<AnalyticsPanel />);
        await waitForInitialRunsLoad();
        await selectEngine('Copula Analysis', 'function_name=copula');

        fireEvent.change(screen.getByLabelText('Left Samples (comma-separated)'), { target: { value: '0.1,,0.3' } });
        fireEvent.click(screen.getByRole('button', { name: /Run Analysis/i }));

        expect(await screen.findByText('Left Samples contains an empty value.')).toBeTruthy();
        expect(mockFetchApi).not.toHaveBeenCalled();
    });

    it('rejects trailing commas in comma-separated numeric lists', async () => {
        render(<AnalyticsPanel />);
        await waitForInitialRunsLoad();
        await selectEngine('Copula Analysis', 'function_name=copula');

        fireEvent.change(screen.getByLabelText('Left Samples (comma-separated)'), { target: { value: '0.1,0.3,' } });
        fireEvent.click(screen.getByRole('button', { name: /Run Analysis/i }));

        expect(await screen.findByText('Left Samples contains an empty value.')).toBeTruthy();
        expect(mockFetchApi).not.toHaveBeenCalled();
    });

    it('rejects required numeric lists when empty', async () => {
        render(<AnalyticsPanel />);
        await waitForInitialRunsLoad();
        await selectEngine('Tail Risk (EVT)', 'function_name=tail-risk');

        fireEvent.change(screen.getByLabelText('Samples (comma-separated numbers)'), { target: { value: '   ' } });
        fireEvent.click(screen.getByRole('button', { name: /Run Analysis/i }));

        expect(await screen.findByText('Samples must contain at least one number.')).toBeTruthy();
        expect(mockFetchApi).not.toHaveBeenCalled();
    });

    it('rejects invalid numeric tokens in comma-separated sample lists', async () => {
        render(<AnalyticsPanel />);
        await waitForInitialRunsLoad();
        await selectEngine('Copula Analysis', 'function_name=copula');

        fireEvent.change(screen.getByLabelText('Left Samples (comma-separated)'), { target: { value: '0.1, nope, 0.3' } });
        fireEvent.click(screen.getByRole('button', { name: /Run Analysis/i }));

        expect(await screen.findByText('Left Samples contains an invalid number: nope.')).toBeTruthy();
        expect(mockFetchApi).not.toHaveBeenCalled();
    });


    it('rejects invalid causal evidence JSON instead of silently using an empty object', async () => {
        render(<AnalyticsPanel />);
        await waitForInitialRunsLoad();
        await selectEngine('Causal Analysis', 'function_name=causal');

        fireEvent.change(screen.getByLabelText('Evidence (JSON object)'), { target: { value: '{bad json' } });
        fireEvent.click(screen.getByRole('button', { name: /Run Analysis/i }));

        expect(await screen.findByText('Evidence must be valid JSON.')).toBeTruthy();
        expect(mockFetchApi).not.toHaveBeenCalled();
    });

    it('preserves optional blank causal fields while accepting valid JSON objects', async () => {
        render(<AnalyticsPanel />);
        await waitForInitialRunsLoad();
        await selectEngine('Causal Analysis', 'function_name=causal');

        fireEvent.change(screen.getByLabelText('Evidence (JSON object)'), { target: { value: '' } });
        fireEvent.change(screen.getByLabelText('Interventions (JSON object)'), { target: { value: '{"Smoking":"No"}' } });
        fireEvent.change(screen.getByLabelText('Treatment (optional)'), { target: { value: '' } });
        fireEvent.change(screen.getByLabelText('Outcome (optional)'), { target: { value: '' } });
        fireEvent.click(screen.getByRole('button', { name: /Run Analysis/i }));

        await waitFor(() => expect(mockFetchApi).toHaveBeenCalledWith(
            '/v1/analytics/causal',
            expect.objectContaining({
                method: 'POST',
                body: expect.any(String),
            }),
        ));
        const request = mockFetchApi.mock.calls.find(([endpoint]) => endpoint === '/v1/analytics/causal');
        const payload = JSON.parse(String(request?.[1]?.body));
        expect(payload).toEqual(expect.objectContaining({
            evidence: {},
            interventions: { Smoking: 'No' },
        }));
        expect(payload).not.toHaveProperty('treatment');
        expect(payload).not.toHaveProperty('outcome');
    });

    it('rejects malformed graph edges instead of dropping them', async () => {
        render(<AnalyticsPanel />);
        await waitForInitialRunsLoad();
        await selectEngine('Network Centrality', 'function_name=centrality');

        fireEvent.change(screen.getByLabelText('Edges (one per line: source->target)'), { target: { value: 'A->B\nmalformed-edge' } });
        fireEvent.click(screen.getByRole('button', { name: /Run Analysis/i }));

        expect(await screen.findByText('Edges contains an invalid edge: malformed-edge. Use source->target.')).toBeTruthy();
        expect(mockFetchApi).not.toHaveBeenCalled();
    });

    it('rejects invalid VAR series JSON instead of silently using an empty series', async () => {
        render(<AnalyticsPanel />);
        await waitForInitialRunsLoad();
        await selectEngine('Time Series (VAR)', 'function_name=time-series');

        fireEvent.change(screen.getByLabelText('Series (JSON object: variable -> number[])'), { target: { value: '{not json' } });
        fireEvent.click(screen.getByRole('button', { name: /Run Analysis/i }));

        expect(await screen.findByText('Series must be valid JSON.')).toBeTruthy();
        expect(mockFetchApi).not.toHaveBeenCalled();
    });

    it('rejects invalid payoff matrix JSON instead of silently using defaults', async () => {
        render(<AnalyticsPanel />);
        await waitForInitialRunsLoad();
        await selectEngine('Game Theory', 'function_name=game-theory');

        fireEvent.change(screen.getByLabelText('Payoff Matrix - Row Player (JSON 2D array)'), { target: { value: '[[' } });
        fireEvent.click(screen.getByRole('button', { name: /Run Analysis/i }));

        expect(await screen.findByText('Payoff Matrix - Row Player must be valid JSON.')).toBeTruthy();
        expect(mockFetchApi).not.toHaveBeenCalled();
    });

    it('rejects invalid optional reference distribution JSON when provided', async () => {
        render(<AnalyticsPanel />);
        await waitForInitialRunsLoad();
        await selectEngine('Information Theory', 'function_name=info-metrics');

        fireEvent.change(screen.getByLabelText('Reference Distribution (JSON object, optional)'), { target: { value: '{invalid' } });
        fireEvent.click(screen.getByRole('button', { name: /Run Analysis/i }));

        expect(await screen.findByText('Reference Distribution must be valid JSON.')).toBeTruthy();
        expect(mockFetchApi).not.toHaveBeenCalled();
    });

    it('rejects Brier outcomes outside 0 or 1 and does not coerce them', async () => {
        render(<AnalyticsPanel />);
        await waitForInitialRunsLoad();
        await selectEngine('Brier Calibration', 'function_name=brier-calibration');

        fireEvent.change(screen.getByLabelText('Outcomes (comma-separated 0/1)'), { target: { value: '1, 2, 0' } });
        fireEvent.click(screen.getByRole('button', { name: /Run Analysis/i }));

        expect(await screen.findByText('Outcomes must contain only 0 or 1 values. Invalid token: 2.')).toBeTruthy();
        expect(mockFetchApi).not.toHaveBeenCalled();
    });

    it('rejects Brier predictions whose length does not match outcomes', async () => {
        render(<AnalyticsPanel />);
        await waitForInitialRunsLoad();
        await selectEngine('Brier Calibration', 'function_name=brier-calibration');

        fireEvent.change(screen.getByLabelText('Outcomes (comma-separated 0/1)'), { target: { value: '0, 1' } });
        fireEvent.click(screen.getByRole('button', { name: /Run Analysis/i }));

        expect(await screen.findByText('Agent predictions for agent-a must match the outcomes length.')).toBeTruthy();
        expect(mockFetchApi).not.toHaveBeenCalled();
    });

    it('sends valid Brier 0/1 outcomes without changing their values', async () => {
        render(<AnalyticsPanel />);
        await waitForInitialRunsLoad();
        await selectEngine('Brier Calibration', 'function_name=brier-calibration');

        fireEvent.change(screen.getByLabelText('Outcomes (comma-separated 0/1)'), { target: { value: '0, 1, 0' } });
        fireEvent.click(screen.getByRole('button', { name: /Run Analysis/i }));

        await waitFor(() => expect(mockFetchApi).toHaveBeenCalledWith(
            '/v1/analytics/brier-calibration',
            expect.objectContaining({
                method: 'POST',
                body: expect.any(String),
            }),
        ));
        const request = mockFetchApi.mock.calls.find(([endpoint]) => endpoint === '/v1/analytics/brier-calibration');
        expect(JSON.parse(String(request?.[1]?.body))).toEqual(expect.objectContaining({
            outcomes: [0, 1, 0],
        }));
    });
});
