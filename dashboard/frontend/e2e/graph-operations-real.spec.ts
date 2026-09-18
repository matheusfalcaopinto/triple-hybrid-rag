import { expect, test, type Response as PlaywrightResponse } from '@playwright/test';
import { mkdirSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';

interface RealFlowCredentials {
    email: string;
    password: string;
    tenant_a: string;
}

const enabled = process.env.THR_REAL_GRAPH_OPS_E2E === '1';
const credentialsPath = process.env.THR_REAL_FLOW_CREDENTIALS_FILE;
const frontendUrl = process.env.THR_REAL_FLOW_FRONTEND_URL ?? 'https://127.0.0.1:5183';
const artifactDir = process.env.THR_REAL_FLOW_ARTIFACT_DIR ?? mkdtempSync(path.join(tmpdir(), 'thr-real-graph-ops-'));

test.skip(
    !enabled,
    'Set THR_REAL_GRAPH_OPS_E2E=1 with THR_REAL_FLOW_CREDENTIALS_FILE to run real graph operation browser contracts.',
);

test.describe('real graph operation controls', () => {
    test('runs v1 graph operations from the Graph UI against the live backend', async ({ page }) => {
        test.setTimeout(180_000);
        expect(credentialsPath, 'THR_REAL_FLOW_CREDENTIALS_FILE is required').toBeTruthy();
        const credentials = JSON.parse(readFileSync(credentialsPath as string, 'utf8')) as RealFlowCredentials;
        const runId = Date.now().toString(36);
        const events: Array<Record<string, unknown>> = [];
        mkdirSync(artifactDir, { recursive: true });
        const log = async (step: string, response: PlaywrightResponse) => {
            const body = await response.json().catch(() => ({}));
            events.push({ step, status: response.status(), body });
            writeFileSync(path.join(artifactDir, 'real-graph-operations-events.json'), JSON.stringify(events, null, 2), 'utf8');
            return body as Record<string, unknown>;
        };

        await page.goto(frontendUrl, { waitUntil: 'domcontentloaded' });
        await page.getByLabel('Email').fill(credentials.email);
        await page.getByLabel('Password').fill(credentials.password);
        await page.getByRole('button', { name: /sign in/i }).click();
        await expect(page.locator('.sidebar-logo h1')).toHaveText('Triple-Hybrid-RAG', { timeout: 15_000 });
        await page.locator('.tenant-selector-dropdown').selectOption(credentials.tenant_a);

        await page.getByRole('button', { name: 'Graph Visualization' }).click();
        await expect(page.getByRole('heading', { name: 'Knowledge Graph' })).toBeVisible({ timeout: 15_000 });
        await expect(page.getByText('Graph Operations')).toBeVisible({ timeout: 15_000 });

        await page.getByLabel('Fact ID').fill(`fact:${runId}`);
        await page.getByLabel('Event ID').fill(`event:${runId}`);
        await page.getByLabel('Topic ID').fill(`topic:${runId}`);
        await page.getByLabel('Source ID').fill(`dashboard:${runId}`);
        await page.getByLabel('Graph Event Type').fill('CONTESTED');

        const providerPromise = page.waitForResponse((response) => response.url().includes('/v1/graphs/provider-status'));
        await page.getByRole('button', { name: 'Check Provider Status' }).click();
        const providerBody = await log('provider_status', await providerPromise);
        expect(providerBody.operation).toBe('provider_status');
        await expect(page.getByText('"operation": "provider_status"')).toBeVisible({ timeout: 15_000 });

        const urlPromise = page.waitForResponse((response) => response.url().includes('/v1/graphs/provenance-url-health'));
        await page.getByRole('button', { name: 'Validate Provenance URL' }).click();
        const urlBody = await log('provenance_url_health', await urlPromise);
        expect(urlBody.operation).toBe('url_validation');
        expect(urlBody.external_services_used).not.toBe(true);
        await expect(page.getByText('"operation": "url_validation"')).toBeVisible({ timeout: 15_000 });

        const temporalPromise = page.waitForResponse((response) => response.url().includes('/v1/graphs/temporal-decay'));
        await page.getByRole('button', { name: 'Apply Temporal Decay' }).click();
        const temporalBody = await log('temporal_decay', await temporalPromise);
        expect(temporalBody.operation).toBe('temporal_decay');
        await expect(page.getByText('"operation": "temporal_decay"')).toBeVisible({ timeout: 15_000 });

        const cascadePromise = page.waitForResponse((response) => response.url().includes('/v1/graphs/cascade-reevaluate'));
        await page.getByRole('button', { name: 'Run Cascade Re-evaluation' }).click();
        const cascadeResponse = await cascadePromise;
        const cascadeBody = await log('cascade_reevaluate', cascadeResponse);
        expect(cascadeResponse.ok(), JSON.stringify(cascadeBody).slice(0, 800)).toBe(true);
        expect(cascadeBody.operation).toBe('cascade_reevaluate');
        await expect(page.getByText('"operation": "cascade_reevaluate"')).toBeVisible({ timeout: 15_000 });

        const appendPromise = page.waitForResponse((response) => response.url().endsWith('/v1/graphs/events'));
        await page.getByRole('button', { name: 'Append Graph Event' }).click();
        const appendResponse = await appendPromise;
        const appendBody = await log('event_append', appendResponse);
        expect(appendResponse.ok(), JSON.stringify(appendBody).slice(0, 800)).toBe(true);
        expect(appendBody.operation).toBe('event_append');
        await expect(page.getByText('"operation": "event_append"')).toBeVisible({ timeout: 15_000 });

        const replayPromise = page.waitForResponse((response) => response.url().includes('/v1/graphs/events/replay'));
        await page.getByRole('button', { name: 'Replay Graph Events' }).click();
        const replayResponse = await replayPromise;
        const replayBody = await log('event_replay', replayResponse);
        expect(replayResponse.ok(), JSON.stringify(replayBody).slice(0, 800)).toBe(true);
        expect(replayBody.operation).toBe('event_replay');
        await expect(page.getByText('"operation": "event_replay"')).toBeVisible({ timeout: 15_000 });

        await test.info().attach('real-graph-operations-events', {
            body: JSON.stringify({ artifactDir, events }, null, 2),
            contentType: 'application/json',
        });
    });
});
