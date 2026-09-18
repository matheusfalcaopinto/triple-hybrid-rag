import { expect, test, type Response as PlaywrightResponse } from '@playwright/test';
import { mkdirSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';

interface RealFlowCredentials {
    email: string;
    password: string;
    tenant_a: string;
}

const enabled = process.env.THR_REAL_STRUCTURED_OUTPUT_E2E === '1';
const credentialsPath = process.env.THR_REAL_FLOW_CREDENTIALS_FILE;
const frontendUrl = process.env.THR_REAL_FLOW_FRONTEND_URL ?? 'https://127.0.0.1:5183';
const artifactDir = process.env.THR_REAL_FLOW_ARTIFACT_DIR ?? mkdtempSync(path.join(tmpdir(), 'thr-real-structured-output-'));

test.skip(!enabled, 'Set THR_REAL_STRUCTURED_OUTPUT_E2E=1 with THR_REAL_FLOW_CREDENTIALS_FILE to run real structured-output browser contracts.');

function readCredentials(): RealFlowCredentials {
    expect(credentialsPath, 'THR_REAL_FLOW_CREDENTIALS_FILE is required').toBeTruthy();
    return JSON.parse(readFileSync(credentialsPath as string, 'utf8')) as RealFlowCredentials;
}

async function responseBody(response: PlaywrightResponse) {
    return await response.json().catch(async () => ({ text: (await response.text().catch(() => '')).slice(0, 2_000) }));
}

test('generates schema-valid JSON through Providers structured-output UI', async ({ page }) => {
    test.setTimeout(240_000);
    mkdirSync(artifactDir, { recursive: true });
    const artifactPath = path.join(artifactDir, 'real-structured-output-events.json');
    const screenshotPath = path.join(artifactDir, 'real-structured-output-result.png');
    const events: Array<Record<string, unknown>> = [];
    const persist = () => writeFileSync(artifactPath, JSON.stringify(events, null, 2), 'utf8');
    const credentials = readCredentials();

    await page.goto(frontendUrl, { waitUntil: 'domcontentloaded' });
    await page.getByLabel('Email').fill(credentials.email);
    await page.getByLabel('Password').fill(credentials.password);
    await page.getByRole('button', { name: /sign in/i }).click();
    await expect(page.locator('.sidebar-logo h1')).toHaveText('Triple-Hybrid-RAG', { timeout: 15_000 });
    await page.locator('.tenant-selector-dropdown').selectOption(credentials.tenant_a);
    await page.getByRole('button', { name: 'Providers' }).click();
    await expect(page.getByRole('heading', { name: 'Structured output' })).toBeVisible({ timeout: 15_000 });

    await page.getByLabel('Prompt').fill('Return JSON with answer exactly "cerulean" for this local structured output smoke test.');
    await page.getByLabel('JSON schema').fill(JSON.stringify({
        type: 'object',
        additionalProperties: false,
        required: ['answer'],
        properties: { answer: { type: 'string' } },
    }, null, 2));
    await page.getByLabel('Max output tokens').fill('128');

    const requestPromise = page.waitForRequest((request) => request.url().endsWith('/v1/providers/structured-output'));
    const responsePromise = page.waitForResponse((response) => response.url().endsWith('/v1/providers/structured-output'));
    await page.getByRole('button', { name: 'Generate structured output' }).click();
    const request = await requestPromise;
    const requestBody = request.postDataJSON() as Record<string, unknown>;
    expect(request.headers()['x-tenant-id']).toBe(credentials.tenant_a);
    expect(requestBody).not.toHaveProperty('base_url');
    expect(requestBody).not.toHaveProperty('api_key');
    expect(requestBody).toMatchObject({ max_output_tokens: 128 });

    const response = await responsePromise;
    const body = await responseBody(response) as Record<string, unknown>;
    events.push({
        step: 'structured_output_generate',
        status: response.status(),
        ok: response.ok(),
        request_body_keys: Object.keys(requestBody).sort(),
        body,
    });
    persist();

    expect(response.ok(), JSON.stringify(body).slice(0, 1_200)).toBe(true);
    expect(body.tenant_id).toBe(credentials.tenant_a);
    expect(body.provider, JSON.stringify(body).slice(0, 1_200)).toBeTruthy();
    expect(body.model, JSON.stringify(body).slice(0, 1_200)).toBeTruthy();
    expect((body.validation as { schema_valid?: unknown } | undefined)?.schema_valid).toBe(true);
    expect((body.validation as { output_valid?: unknown } | undefined)?.output_valid).toBe(true);
    expect(body.output && typeof body.output === 'object').toBe(true);
    expect(typeof (body.output as { answer?: unknown }).answer).toBe('string');

    await expect(page.getByText('schema valid')).toBeVisible({ timeout: 15_000 });
    await expect(page.getByText('output valid')).toBeVisible();
    await page.screenshot({ path: screenshotPath, fullPage: true });
    events.push({ step: 'screenshot', path: screenshotPath });
    persist();

    const otherTenant = await page.locator('.tenant-selector-dropdown option').evaluateAll((options, currentTenant) => {
        const match = options.find((option) =>
            option instanceof HTMLOptionElement &&
            option.value &&
            option.value !== currentTenant
        );
        return match instanceof HTMLOptionElement ? match.value : null;
    }, credentials.tenant_a);
    expect(otherTenant, 'real structured-output reset check requires a second visible tenant option').toBeTruthy();
    await page.locator('.tenant-selector-dropdown').selectOption(otherTenant as string);
    await expect(page.getByText((body.output as { answer: string }).answer, { exact: false })).toHaveCount(0);
    events.push({ step: 'tenant_switch_cleared_result', tenant: otherTenant });
    persist();

    await test.info().attach('real-structured-output-events', {
        body: JSON.stringify({ artifactDir, events }, null, 2),
        contentType: 'application/json',
    });
});
