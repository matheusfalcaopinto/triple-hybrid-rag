import { test, expect, type Page } from '@playwright/test';

import { stubCommonRoutes } from './_fixtures';

/**
 * Analytics — analytics engine page.
 */

async function stubAnalyticsRoutes(page: Page) {
    const brierHistoryResponse = {
        engine: 'brier-calibration',
        function_version: 'v1',
        status: 'ok',
        degraded: false,
        source: 'triple_hybrid_rag.evaluation.brier_calibration',
        inputs: { agent_predictions: { 'agent-a': [0.9] }, outcomes: [1] },
        result: {
            bias_system: {
                algorithm_version: 'bias-system/v1',
                reports: [
                    {
                        agent_id: 'agent-history',
                        weights: { accuracy: 1 },
                        brier: 0.01,
                        monthly_evolution: { latest: 0.01 },
                        shown: true,
                        contrarian: false,
                    },
                ],
                prediction_records: 1,
                historical_records: 1,
                reference_verification: 'caller_supplied',
            },
            prediction_references: ['history-ref'],
        },
        analytics_run: { run_id: 'brier-history-run', status: 'completed', persisted: true },
    };

    await page.route(/\/v1\/analytics\/runs(?:\/[^/?]+)?(?:\?.*)?$/, async (route) => {
        const request = route.request();
        const url = new URL(request.url());
        const parts = url.pathname.split('/').filter(Boolean);
        const runId = parts[3] ? decodeURIComponent(parts[3]) : null;
        if (request.method() === 'GET' && !runId) {
            const functionName = url.searchParams.get('function_name');
            await route.fulfill({
                status: 200,
                contentType: 'application/json',
                body: JSON.stringify({
                    tenant_id: 'default',
                    runs: functionName === 'brier-calibration' ? [
                        {
                            run_id: 'brier-history-run',
                            function_name: 'brier-calibration',
                            function_version: 'v1',
                            status: 'completed',
                            persisted: true,
                            created_at: '2026-09-08T01:00:00Z',
                            completed_at: '2026-09-08T01:00:01Z',
                            error: null,
                        },
                    ] : [],
                }),
            });
            return;
        }
        if (request.method() === 'GET' && runId === 'brier-history-run') {
            await route.fulfill({
                status: 200,
                contentType: 'application/json',
                body: JSON.stringify({
                    tenant_id: 'default',
                    analytics_run: {
                        run_id: 'brier-history-run',
                        function_name: 'brier-calibration',
                        function_version: 'v1',
                        status: 'completed',
                        persisted: true,
                        created_at: '2026-09-08T01:00:00Z',
                        completed_at: '2026-09-08T01:00:01Z',
                        error: null,
                    },
                    inputs: brierHistoryResponse.inputs,
                    response: brierHistoryResponse,
                    metadata: {},
                    created_at: '2026-09-08T01:00:00Z',
                    completed_at: '2026-09-08T01:00:01Z',
                    error: null,
                }),
            });
            return;
        }
        await route.fulfill({ status: 404, contentType: 'application/json', body: JSON.stringify({ detail: 'Analytics run not found' }) });
    });

    await page.route(/\/v1\/analytics\/monte-carlo(?:\?.*)?$/, async (route) => {
        await route.fulfill({
            status: 200,
            contentType: 'application/json',
            body: JSON.stringify({
                mean_terminal_value: 1.04,
                var_95: 0.12,
                path_count: 1000,
            }),
        });
    });

    await page.route(/\/v1\/analytics\/evidence-chain-confidence(?:\?.*)?$/, async (route) => {
        const request = route.request();
        const payload = request.postDataJSON() as Record<string, unknown>;
        expect(request.headers()['x-tenant-id']).toBe('default');
        expect(payload).not.toHaveProperty('tenant_id');
        expect(payload.root_id).toBe('claim:root');
        expect(payload.target_id).toBe('evidence:target');
        expect(Array.isArray(payload.hops)).toBe(true);
        expect(payload.per_hop_decay).toBe(0.85);
        await route.fulfill({
            status: 200,
            contentType: 'application/json',
            body: JSON.stringify({
                engine: 'evidence-chain-confidence',
                function_version: 'v1',
                status: 'ok',
                degraded: false,
                source: 'triple_hybrid_rag.graph.evidence_chain',
                inputs: payload,
                result: {
                    chain_id: 'evidence-chain:mock',
                    root_id: 'claim:root',
                    target_id: 'evidence:target',
                    hop_count: 2,
                    per_hop_decay: 0.85,
                    final_confidence: 0.68816,
                    is_valid: true,
                    warnings: [],
                    topology_path: ['claim:root', 'chunk:1', 'evidence:target'],
                    contributions: [
                        { sequence: 0, hop_confidence: 0.92, contribution: 0.782 },
                        { sequence: 1, hop_confidence: 0.88, contribution: 0.748 },
                    ],
                    evidence_chain_contract: 'evidence-chain-confidence/v1',
                },
                warnings: [],
                analytics_run: { run_id: 'mock-run', status: 'not_persisted', persisted: false },
            }),
        });
    });

    await page.route(/\/v1\/analytics\/brier-calibration(?:\?.*)?$/, async (route) => {
        const request = route.request();
        const payload = request.postDataJSON() as Record<string, unknown>;
        expect(request.headers()['x-tenant-id']).toBe('default');
        expect(payload).not.toHaveProperty('tenant_id');
        if (payload.guardrail_threshold === 0.409) {
            await route.fulfill({
                status: 409,
                contentType: 'application/json',
                body: JSON.stringify({ detail: { reason: 'brier_calibration_disabled', error: 'disabled by feature gate' } }),
            });
            return;
        }
        expect(payload.outcomes).toEqual([1, 0, 1]);
        expect(payload.include_monthly_evolution).toBe(true);
        expect(payload.include_correction_multipliers).toBe(true);
        expect(payload.agent_weights).toEqual({ 'agent-a': 0.7, 'agent-b': 0.3 });
        expect(payload.dimension_weights).toEqual({ accuracy: { 'agent-a': 0.8, 'agent-b': 0.2 } });
        expect(payload.prediction_dimensions).toEqual(['accuracy', 'evidence_quality', 'timeliness']);
        expect(payload.prediction_references).toEqual(['caller-ref-1', 'caller-ref-2', 'caller-ref-3']);
        await route.fulfill({
            status: 200,
            contentType: 'application/json',
            body: JSON.stringify({
                engine: 'brier-calibration',
                function_version: 'v1',
                status: 'ok',
                degraded: false,
                source: 'triple_hybrid_rag.evaluation.brier_calibration',
                inputs: payload,
                result: {
                    agent_scores: { 'agent-a': 0.056667, 'agent-b': 0.1875 },
                    guardrails: { flagged_agents: [], mean_score: 0.122083, threshold: 0.2, all_within: true },
                    correction_multipliers: {
                        'agent-a': {
                            agent_id: 'agent-a',
                            brier_score: 0.056667,
                            prediction_count: 3,
                            within_guardrails: true,
                            correction_multiplier: 1.154666,
                        },
                    },
                    monthly_evolution: {
                        latest_mean: 0.1,
                        overall_mean: 0.12,
                        trend: { direction: 'improving', slope: -0.01, strength: 'weak' },
                    },
                    bias_system: {
                        algorithm_version: 'bias-system/v1',
                        reports: [
                            {
                                agent_id: 'agent-a',
                                weights: { accuracy: 0.8 },
                                brier: 0.056667,
                                monthly_evolution: { latest: 0.04 },
                                shown: true,
                                contrarian: false,
                            },
                            {
                                agent_id: 'agent-b',
                                weights: { accuracy: 0.2 },
                                brier: 0.1875,
                                monthly_evolution: { latest: 0.12 },
                                shown: false,
                                contrarian: true,
                            },
                        ],
                        prediction_records: 3,
                        historical_records: 4,
                        reference_verification: 'caller_supplied',
                    },
                    prediction_references: ['caller-ref-1', 'caller-ref-2'],
                    external_services_used: false,
                    brier_calibration_contract: 'brier-calibration/v1',
                },
                warnings: [],
                analytics_run: { run_id: 'mock-run', status: 'not_persisted', persisted: false },
            }),
        });
    });
}

test.describe('Analytics', () => {
    test.beforeEach(async ({ page }) => {
        await stubCommonRoutes(page);
        await stubAnalyticsRoutes(page);
        await page.goto('/');
    });

    test('navigates to the Analytics page and renders the heading', async ({ page }) => {
        await page.locator('nav.sidebar-nav').getByText('Analytics', { exact: true }).click();
        await expect(page.locator('h2')).toContainText(/Analytics/);
        await expect(page.getByRole('button', { name: 'Evidence Chain Confidence' })).toBeVisible();
        await expect(page.getByRole('button', { name: 'Brier Calibration' })).toBeVisible();
    });

    test('runs the default analytics engine through the v1 endpoint', async ({ page }) => {
        await page.locator('nav.sidebar-nav').getByText('Analytics', { exact: true }).click();
        await page.getByRole('button', { name: /Run Analysis/ }).click();
        await expect(page.getByText('Mean Terminal Value')).toBeVisible();
    });

    test('runs evidence-chain confidence with tenant-scoped accepted payload', async ({ page }) => {
        await page.locator('nav.sidebar-nav').getByText('Analytics', { exact: true }).click();
        await page.getByRole('button', { name: 'Evidence Chain Confidence' }).click();
        await page.getByRole('button', { name: /Run Analysis/ }).click();
        await expect(page.getByText('Final Confidence')).toBeVisible();
        await expect(page.getByText('0.68816')).toBeVisible();
        await expect(page.getByText('Evidence Chain Contract')).toBeVisible();
    });

    test('runs Brier calibration and surfaces feature-gate errors', async ({ page }) => {
        await page.locator('nav.sidebar-nav').getByText('Analytics', { exact: true }).click();
        await page.getByRole('button', { name: 'Brier Calibration' }).click();
        await page.getByRole('button', { name: /Run Analysis/ }).click();
        await expect(page.getByText('Agent Scores')).toBeVisible();
        await expect(page.getByText('Brier Calibration Contract')).toBeVisible();
        await expect(page.getByText('Bias System Reports')).toBeVisible();
        await expect(page.getByText('caller_supplied')).toHaveCount(0);
        await expect(page.getByText('caller provided; not independently verified by this run')).toBeVisible();
        await expect(page.getByRole('heading', { name: 'Prediction References (Caller Provided)' })).toBeVisible();
        await expect(page.getByText('true').first()).toBeVisible();

        await page.getByRole('button', { name: 'brier-history-run' }).click();
        await expect(page.getByText('agent-history')).toBeVisible();
        await expect(page.getByText('history-ref').first()).toBeVisible();

        await page.locator('#af-guardrail_threshold').fill('0.409');
        await page.getByRole('button', { name: /Run Analysis/ }).click();
        await expect(page.getByText('brier_calibration_disabled: disabled by feature gate')).toBeVisible();
    });

    test('blocks malformed analytics JSON before submit', async ({ page }) => {
        await page.locator('nav.sidebar-nav').getByText('Analytics', { exact: true }).click();
        await page.getByRole('button', { name: 'Evidence Chain Confidence' }).click();
        await page.locator('#af-hops_json').fill('{bad json');
        await page.getByRole('button', { name: /Run Analysis/ }).click();
        await expect(page.locator('.config-alert-error')).toContainText(/JSON|Expected|Unexpected/i);
    });
});
