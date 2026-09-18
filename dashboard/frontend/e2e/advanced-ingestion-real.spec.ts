import { expect, test } from '@playwright/test';
import { execFileSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';

interface RealFlowCredentials {
    email: string;
    password: string;
    tenant_a: string;
    tenant_b: string;
}

const enabled = process.env.THR_REAL_ADVANCED_INGESTION_E2E === '1';
const credentialsPath = process.env.THR_REAL_FLOW_CREDENTIALS_FILE;
const frontendUrl = process.env.THR_REAL_FLOW_FRONTEND_URL ?? 'https://127.0.0.1:5183';
const artifactDir = process.env.THR_REAL_FLOW_ARTIFACT_DIR ?? mkdtempSync(path.join(tmpdir(), 'thr-real-advanced-ingestion-'));

test.skip(
    !enabled,
    'Set THR_REAL_ADVANCED_INGESTION_E2E=1 with THR_REAL_FLOW_CREDENTIALS_FILE to run the real advanced ingestion browser contract.',
);

test.describe('real advanced ingestion controls', () => {
    test('uses safe bundle/feed contracts against the live backend', async ({ page }) => {
        test.setTimeout(180_000);
        expect(credentialsPath, 'THR_REAL_FLOW_CREDENTIALS_FILE is required').toBeTruthy();
        const credentials = JSON.parse(readFileSync(credentialsPath as string, 'utf8')) as RealFlowCredentials;
        const runId = Date.now().toString(36);
        const bundleDir = path.join(artifactDir, `code-bundle-${runId}`);
        const bundlePath = path.join(artifactDir, `code-bundle-${runId}.zip`);
        const events: Array<Record<string, unknown>> = [];
        mkdirSync(bundleDir, { recursive: true });
        mkdirSync(artifactDir, { recursive: true });
        execFileSync('python3', ['-c', `
from pathlib import Path
import zipfile
bundle_dir = Path(${JSON.stringify(bundleDir)})
bundle_dir.mkdir(parents=True, exist_ok=True)
(bundle_dir / 'README.md').write_text('Synthetic advanced ingestion code bundle ${runId}\\n', encoding='utf-8')
(bundle_dir / 'app.py').write_text('def answer():\\n    return "cerulean"\\n', encoding='utf-8')
with zipfile.ZipFile(${JSON.stringify(bundlePath)}, 'w') as zf:
    for path in sorted(bundle_dir.rglob('*')):
        zf.write(path, path.relative_to(bundle_dir).as_posix())
`]);

        const log = (step: string, data: Record<string, unknown> = {}) => {
            events.push({ step, ...data });
        };

        await page.goto(frontendUrl, { waitUntil: 'domcontentloaded' });
        await page.getByLabel('Email').fill(credentials.email);
        await page.getByLabel('Password').fill(credentials.password);
        const loginResponsePromise = page.waitForResponse((response) => response.url().includes('/api/auth/login'));
        await page.getByRole('button', { name: /sign in/i }).click();
        expect((await loginResponsePromise).ok()).toBe(true);
        await page.locator('.tenant-selector-dropdown').selectOption(credentials.tenant_a);
        const capability = await page.evaluate(async ({ tenant }) => {
            const response = await fetch('/v1/ingestion/capabilities', {
                credentials: 'include',
                headers: { 'X-Tenant-ID': tenant },
            });
            const body = await response.json().catch(() => ({}));
            return { status: response.status, ok: response.ok, body };
        }, { tenant: credentials.tenant_a });
        log('capabilities', capability as unknown as Record<string, unknown>);
        expect(
            capability.ok,
            `Backend must publish authenticated /v1/ingestion/capabilities for the selected tenant. Response: ${JSON.stringify(capability.body).slice(0, 800)}`,
        ).toBe(true);

        await page.getByRole('button', { name: 'File Ingestion' }).click();
        await expect(page.getByRole('heading', { name: 'Advanced Sources' })).toBeVisible({ timeout: 15_000 });
        await expect(page.getByText('Local filesystem paths are not submitted from the frontend.')).toBeVisible();

        await page.locator('#code-collection').fill(`code-${runId}`);
        await page.locator('#code-bundle').setInputFiles(bundlePath);
        const codeResponsePromise = page.waitForResponse((response) => response.url().includes('/v1/ingestion/code'));
        await page.getByRole('button', { name: 'Start code ingestion' }).click();
        const codeResponse = await codeResponsePromise;
        const codeBody = await codeResponse.json().catch(() => ({}));
        log('code_ingestion', { status: codeResponse.status(), body: codeBody });
        expect(
            codeResponse.ok(),
            `Backend must accept explicit archive uploads at /v1/ingestion/code. Response: ${JSON.stringify(codeBody).slice(0, 800)}`,
        ).toBe(true);
        await expect(page.getByText(bundlePath.split('/').pop() as string, { exact: true })).toBeVisible({ timeout: 15_000 });
        await expect(page.getByText('Files', { exact: true })).toBeVisible({ timeout: 15_000 });

        await page.locator('#feed-url').fill('http://127.0.0.1:1/rss.xml');
        await page.getByRole('button', { name: 'Start feed ingestion' }).click();
        await expect(page.getByText(/unsafe_feed_url|not permitted|private|local/i)).toBeVisible({ timeout: 15_000 });

        await test.info().attach('real-advanced-ingestion-events', {
            body: JSON.stringify(events, null, 2),
            contentType: 'application/json',
        });
    });
});
