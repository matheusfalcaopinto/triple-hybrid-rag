import { test, expect } from '@playwright/test';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import path from 'node:path';

// Requires an existing synthetic A/B corpus and an explicitly selected local server.
const enabled = process.env.THR_HTMX_E2E === '1';
test.skip(!enabled, 'Set THR_HTMX_E2E=1 with explicit synthetic credentials and corpus.');

test('HTMX iframe searches canonical evidence and enforces tenant membership', async ({ page, context }) => {
    test.setTimeout(120_000);
    const credentialsPath = process.env.THR_HTMX_CREDENTIALS_FILE;
    const frontend = process.env.THR_E2E_BASE_URL;
    const beacon = process.env.THR_HTMX_BEACON;
    const artifactDir = process.env.THR_HTMX_ARTIFACT_DIR;
    expect(credentialsPath, 'THR_HTMX_CREDENTIALS_FILE is required').toBeTruthy();
    expect(frontend, 'THR_E2E_BASE_URL is required').toBeTruthy();
    expect(beacon, 'THR_HTMX_BEACON is required').toBeTruthy();
    expect(artifactDir, 'THR_HTMX_ARTIFACT_DIR is required').toBeTruthy();
    const origin = new URL(frontend!);
    expect(['localhost', '127.0.0.1', '[::1]']).toContain(origin.hostname);
    const credentials = JSON.parse(readFileSync(credentialsPath!, 'utf8')) as {
        email: string; password: string; tenant_a: string; tenant_b: string;
    };
    for (const key of ['email', 'password', 'tenant_a', 'tenant_b'] as const) {
        expect(credentials[key], `Fixture ${key} is required`).toBeTruthy();
    }
    expect(credentials.tenant_a).not.toBe(credentials.tenant_b);
    mkdirSync(artifactDir!, { recursive: true });
    const events: Array<Record<string, unknown>> = [];
    const record = (step: string, values: Record<string, unknown>) => {
        events.push({ step, ...values });
        writeFileSync(path.join(artifactDir!, 'htmx-events.json'), JSON.stringify(events, null, 2));
    };
    const queryPath = (tenant: string) => `/htmx/search?${new URLSearchParams({ tenant_id: tenant, q: beacon! })}`;
    const anonymous = await page.request.get(new URL(queryPath(credentials.tenant_a), origin).href);
    expect(anonymous.status()).toBe(401);
    record('anonymous_denied', { status: anonymous.status() });

    await page.goto(origin.href, { waitUntil: 'domcontentloaded' });
    await page.getByLabel('Email').fill(credentials.email);
    await page.getByLabel('Password').fill(credentials.password);
    const login = page.waitForResponse(response => new URL(response.url()).pathname === '/api/auth/login');
    await page.getByRole('button', { name: /sign in/i }).click();
    expect((await login).status()).toBe(200);
    const selector = page.locator('.tenant-selector-dropdown');
    await selector.selectOption(credentials.tenant_a);
    await expect(selector).toHaveValue(credentials.tenant_a);
    await page.locator('.nav-item').filter({ hasText: 'HTMX' }).click();
    const frame = page.frameLocator('iframe[title="HTMX Dashboard"]');
    await expect(frame.locator('input[name="tenant_id"]')).toHaveValue(credentials.tenant_a);

    const responseA = page.waitForResponse(response => new URL(response.url()).pathname === '/htmx/search');
    await frame.getByPlaceholder('Enter your query...').fill(beacon!);
    await frame.getByRole('button', { name: /Search/ }).click();
    const searchedA = await responseA;
    expect(searchedA.status()).toBe(200);
    expect(searchedA.request().headers()['hx-request']).toBe('true');
    const cards = frame.locator('.result-card');
    await expect(cards.first()).toContainText(beacon!);
    await expect(cards.first()).toHaveAttribute('data-occurrence-id', /.+/);
    await expect(cards.first()).toHaveAttribute('data-document-id', /.+/);
    record('canonical_search', { status: searchedA.status(), occurrence_present: true, beacon_present: true });

    await selector.selectOption(credentials.tenant_b);
    await expect(frame.locator('input[name="tenant_id"]')).toHaveValue(credentials.tenant_b);
    await expect(frame.locator('.result-card')).toHaveCount(0);
    const responseB = page.waitForResponse(response => new URL(response.url()).pathname === '/htmx/search');
    await frame.getByPlaceholder('Enter your query...').fill(beacon!);
    await frame.getByRole('button', { name: /Search/ }).click();
    expect((await responseB).status()).toBe(200);
    await expect(frame.locator('.result-card')).toHaveCount(0);
    await expect(frame.locator('#results')).toContainText(/No results|returned no/);
    record('tenant_switch', { evidence_count: 0, stale_evidence_visible: false });

    const denied = await page.request.get(new URL(queryPath('unowned-htmx-proof'), origin).href);
    expect(denied.status()).toBe(403);
    const invalid = await page.request.get(new URL(`/htmx/search?q=${encodeURIComponent(beacon!)}`, origin).href);
    expect(invalid.status()).toBe(400);
    record('membership_and_input', { unowned_status: denied.status(), missing_tenant_status: invalid.status() });
    await context.clearCookies();
    const expired = await page.request.get(new URL(queryPath(credentials.tenant_a), origin).href);
    expect(expired.status()).toBe(401);
    record('logged_out', { status: expired.status() });
});
