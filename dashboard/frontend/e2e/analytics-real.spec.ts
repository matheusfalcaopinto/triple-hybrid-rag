import { expect, test } from '@playwright/test';
import { mkdirSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';

interface RealFlowCredentials {
    email: string;
    password: string;
    tenant_a: string;
    tenant_b: string;
}

const enabled = process.env.THR_REAL_ANALYTICS_E2E === '1';
const credentialsPath = process.env.THR_REAL_FLOW_CREDENTIALS_FILE;
const frontendUrl = process.env.THR_REAL_FLOW_FRONTEND_URL ?? 'https://127.0.0.1:5183';
const artifactDir = process.env.THR_REAL_FLOW_ARTIFACT_DIR ?? mkdtempSync(path.join(tmpdir(), 'thr-real-analytics-'));

test.skip(
    !enabled,
    'Set THR_REAL_ANALYTICS_E2E=1 with THR_REAL_FLOW_CREDENTIALS_FILE to run real analytics browser contracts.',
);

test.describe('real analytics engines', () => {
    test('runs evidence-chain confidence and Brier calibration through the Analytics UI', async ({ page }) => {
        test.setTimeout(180_000);
        expect(credentialsPath, 'THR_REAL_FLOW_CREDENTIALS_FILE is required').toBeTruthy();
        const credentials = JSON.parse(readFileSync(credentialsPath as string, 'utf8')) as RealFlowCredentials;
        const events: Array<Record<string, unknown>> = [];
        mkdirSync(artifactDir, { recursive: true });
        const log = (step: string, data: Record<string, unknown> = {}) => {
            events.push({ step, ...data });
            writeFileSync(path.join(artifactDir, 'real-analytics-events.json'), JSON.stringify(events, null, 2), 'utf8');
        };

        await page.goto(frontendUrl, { waitUntil: 'domcontentloaded' });
        await page.getByLabel('Email').fill(credentials.email);
        await page.getByLabel('Password').fill(credentials.password);
        const loginResponsePromise = page.waitForResponse((response) => response.url().includes('/api/auth/login'));
        await page.getByRole('button', { name: /sign in/i }).click();
        expect((await loginResponsePromise).ok()).toBe(true);
        await page.locator('.tenant-selector-dropdown').selectOption(credentials.tenant_a);

        await page.getByRole('button', { name: 'Analytics' }).click();
        await expect(page.getByRole('heading', { name: 'Analytics Dashboard' })).toBeVisible({ timeout: 15_000 });

        await page.getByRole('button', { name: 'Evidence Chain Confidence' }).click();
        const chainResponsePromise = page.waitForResponse((response) => response.url().includes('/v1/analytics/evidence-chain-confidence'));
        await page.getByRole('button', { name: /Run Analysis/ }).click();
        const chainResponse = await chainResponsePromise;
        const chainBody = await chainResponse.json().catch(() => ({}));
        log('evidence_chain_confidence', { status: chainResponse.status(), body: chainBody });
        expect(chainResponse.ok(), JSON.stringify(chainBody).slice(0, 800)).toBe(true);
        await expect(page.getByText('Final Confidence')).toBeVisible({ timeout: 15_000 });
        await expect(page.getByText('Evidence Chain Contract')).toBeVisible({ timeout: 15_000 });

        await page.getByRole('button', { name: 'Brier Calibration' }).click();
        const brierResponsePromise = page.waitForResponse((response) => response.url().includes('/v1/analytics/brier-calibration'));
        await page.getByRole('button', { name: /Run Analysis/ }).click();
        const brierResponse = await brierResponsePromise;
        const brierBody = await brierResponse.json().catch(() => ({}));
        log('brier_calibration', { status: brierResponse.status(), body: brierBody });
        expect(brierResponse.ok(), JSON.stringify(brierBody).slice(0, 800)).toBe(true);
        expect(brierBody).toMatchObject({
            engine: 'brier-calibration',
            function_version: 'v1',
            status: 'ok',
            analytics_run: { persisted: true, status: 'completed' },
        });
        expect(brierBody.result?.agent_scores, JSON.stringify(brierBody).slice(0, 800)).toBeTruthy();
        expect(brierBody.result?.guardrails, JSON.stringify(brierBody).slice(0, 800)).toBeTruthy();
        await expect(page.getByText('Agent Scores')).toBeVisible({ timeout: 15_000 });
        await expect(page.getByRole('heading', { name: 'Guardrails' })).toBeVisible({ timeout: 15_000 });

        await test.info().attach('real-analytics-events', {
            body: JSON.stringify({ artifactDir, events }, null, 2),
            contentType: 'application/json',
        });
    });
});
