import { expect, test, type Page, type Response as PlaywrightResponse } from '@playwright/test';
import { mkdirSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';

type EventLog = Array<Record<string, unknown>>;

interface RealGraphQueueCredentials {
    email: string;
    password: string;
    tenant_a: string;
    tenant_b: string;
    viewer_email?: string;
    viewer_password?: string;
    viewer_tenant?: string;
    flag_off_tenant?: string;
}

interface DirectActionResult extends Record<string, unknown> {
    status: number;
    contentType: string | null;
    bodyPreview: string;
}

interface GraphQueueFixture {
    tenant_a?: {
        expected_operation_id?: string;
        expected_status_text?: string;
        expected_failed_text?: string;
        retry_operation_id?: string;
        recover_limit?: number;
        expect_recover_enabled?: boolean;
        expected_enabled?: boolean;
        expect_flag_disabled_actions?: boolean;
    };
    tenant_b?: {
        forbidden_text_absent?: string;
        expected_empty?: boolean;
        expected_enabled?: boolean;
    };
    flag_off?: {
        expected_message?: string;
    };
}

const enabled = process.env.THR_REAL_GRAPH_QUEUE_E2E === '1';
const credentialsPath = process.env.THR_REAL_GRAPH_QUEUE_CREDENTIALS_FILE;
const fixturePath = process.env.THR_REAL_GRAPH_QUEUE_FIXTURE_FILE;
const frontendUrl = process.env.THR_REAL_GRAPH_QUEUE_FRONTEND_URL ?? process.env.THR_REAL_FLOW_FRONTEND_URL ?? 'https://localhost:5173';
const artifactDir = process.env.THR_REAL_GRAPH_QUEUE_ARTIFACT_DIR ?? mkdtempSync(path.join(tmpdir(), 'thr-real-graph-queue-'));

test.skip(
    !enabled,
    'Set THR_REAL_GRAPH_QUEUE_E2E=1 with THR_REAL_GRAPH_QUEUE_CREDENTIALS_FILE to run real graph write queue browser contracts.',
);

test.describe('real graph write queue browser contract', () => {
    test('keeps queue status and actions scoped to the selected tenant without route mocks', async ({ page }) => {
        test.setTimeout(180_000);
        expect(credentialsPath, 'THR_REAL_GRAPH_QUEUE_CREDENTIALS_FILE is required').toBeTruthy();
        const credentials = readJson<RealGraphQueueCredentials>(credentialsPath as string);
        const fixture = fixturePath ? readJson<GraphQueueFixture>(fixturePath) : {};
        const events: EventLog = [];
        mkdirSync(artifactDir, { recursive: true });

        const log = (step: string, data: Record<string, unknown> = {}) => {
            events.push({ step, ...data });
            writeFileSync(path.join(artifactDir, 'graph-write-queue-real-events.json'), JSON.stringify(events, null, 2), 'utf8');
        };

        page.on('requestfailed', (request) => {
            const url = new URL(request.url());
            if (isGraphQueuePath(url.pathname)) {
                log('request_failed', {
                    method: request.method(),
                    path: `${url.pathname}${url.search}`,
                    failure: request.failure()?.errorText,
                });
            }
        });

        page.on('response', (response) => {
            const url = new URL(response.url());
            if (isGraphQueuePath(url.pathname)) {
                const headers = response.request().headers();
                log('queue_response_seen', {
                    method: response.request().method(),
                    path: `${url.pathname}${url.search}`,
                    status: response.status(),
                    tenantHeader: headers['x-tenant-id'] ?? null,
                });
            }
        });

        await loginAndOpen(page, credentials.email, credentials.password, log);
        await openGraphVisualization(page);

        const queuePanel = page.getByRole('region', { name: 'Graph Write Queue' });
        await expect(queuePanel).toBeVisible({ timeout: 15_000 });

        const tenantAResponse = await selectTenantAndWaitForQueue(page, credentials.tenant_a, log);
        const tenantABody = await readResponseJson(tenantAResponse);
        expect(tenantAResponse.ok(), JSON.stringify(tenantABody).slice(0, 600)).toBe(true);
        expect(tenantAResponse.request().headers()['x-tenant-id']).toBe(credentials.tenant_a);
        await expect(queuePanel.getByText(/Durable queue enabled|Legacy audit status \/ durable queue disabled/)).toBeVisible({ timeout: 15_000 });
        await expect(queuePanel.getByText(/pending · .*running · .*completed · .*failed/)).toBeVisible({ timeout: 15_000 });
        await assertExpectedQueueEnabled(tenantABody, fixture.tenant_a?.expected_enabled, queuePanel);
        log('tenant_a_queue_loaded', summarizeQueueBody(tenantABody));

        if (fixture.tenant_a?.expect_flag_disabled_actions) {
            const recover = await postGraphQueueAction(page, credentials.tenant_a, '/v1/graph/write-queue/recover', { limit: 1 });
            const retry = await postGraphQueueAction(page, credentials.tenant_a, '/v1/graph/write-queue/retry', { operation_id: 'missing-operation-for-gate-proof' });
            for (const result of [recover, retry]) {
                expect(result.status).toBe(503);
                expect(result.bodyPreview).toContain('graph_write_flag_disabled');
                expect(result.bodyPreview).not.toContain(credentials.tenant_b);
            }
            expect(extractQueueEnabled(tenantABody)).toBe(false);
            log('flag_disabled_actions_rejected', { recover, retry });
        }

        const expectedAOperation = fixture.tenant_a?.expected_operation_id;
        if (expectedAOperation) {
            await expect(queuePanel.getByText(expectedAOperation).first()).toBeVisible({ timeout: 15_000 });
        }
        if (fixture.tenant_a?.expected_status_text) {
            await expect(queuePanel.getByText(fixture.tenant_a.expected_status_text).first()).toBeVisible({ timeout: 15_000 });
        }
        if (fixture.tenant_a?.expected_failed_text) {
            await expect(queuePanel.getByText(fixture.tenant_a.expected_failed_text).first()).toBeVisible({ timeout: 15_000 });
        }

        const recoverButton = queuePanel.getByRole('button', { name: 'Recover pending' });
        if (fixture.tenant_a?.expect_flag_disabled_actions) {
            await expect(recoverButton).toBeDisabled();
            for (const retry of await queuePanel.getByRole('button', { name: 'Retry failed' }).all()) {
                await expect(retry).toBeDisabled();
            }
        }
        if (fixture.tenant_a?.expect_recover_enabled) {
            await expect(recoverButton).toBeEnabled({ timeout: 10_000 });
            await queuePanel.getByLabel('Recovery limit').fill('1.5');
            await recoverButton.click();
            await expect(queuePanel.getByText('Recovery limit must be a whole number between 1 and 100.')).toBeVisible({ timeout: 5_000 });
            log('invalid_limit_rejected');
            await queuePanel.getByLabel('Recovery limit').fill(String(fixture.tenant_a?.recover_limit ?? 1));
            const recoverResponsePromise = waitForGraphQueueResponse(page, 'POST', '/v1/graph/write-queue/recover', credentials.tenant_a);
            await recoverButton.click();
            const recoverResponse = await recoverResponsePromise;
            const recoverBody = await readResponseJson(recoverResponse);
            expect(recoverResponse.ok(), JSON.stringify(recoverBody).slice(0, 600)).toBe(true);
            await expect(queuePanel.getByText(/Recovery finished/).first()).toBeVisible({ timeout: 20_000 });
            log('recover_completed', summarizeActionBody(recoverBody));
        } else {
            log('invalid_limit_and_recover_positive_skipped', { reason: 'fixture did not opt into prepared pending queue operation, so recover button may be disabled by zero pending operations' });
        }

        const retryOperationId = fixture.tenant_a?.retry_operation_id;
        if (retryOperationId) {
            await expect(queuePanel.getByText(retryOperationId).first()).toBeVisible({ timeout: 15_000 });
            const retryResponsePromise = waitForGraphQueueResponse(page, 'POST', '/v1/graph/write-queue/retry', credentials.tenant_a);
            await queuePanel.locator('tr', { hasText: retryOperationId }).getByRole('button', { name: 'Retry failed' }).click();
            const retryResponse = await retryResponsePromise;
            const retryBody = await readResponseJson(retryResponse);
            expect(retryResponse.ok(), JSON.stringify(retryBody).slice(0, 600)).toBe(true);
            await expect(queuePanel.getByText(/Retry finished/).first()).toBeVisible({ timeout: 20_000 });
            log('retry_completed', summarizeActionBody(retryBody));
        } else {
            log('retry_positive_skipped', { reason: 'fixture did not provide a failed operation id' });
        }

        const tenantBResponsePromise = waitForGraphQueueResponse(page, 'GET', '/v1/graph/write-queue', credentials.tenant_b);
        await page.locator('.tenant-selector-dropdown').selectOption(credentials.tenant_b);
        await expect(page.locator('.tenant-selector-dropdown')).toHaveValue(credentials.tenant_b, { timeout: 10_000 });
        const tenantBResponse = await tenantBResponsePromise;
        const tenantBBody = await readResponseJson(tenantBResponse);
        expect(tenantBResponse.ok(), JSON.stringify(tenantBBody).slice(0, 600)).toBe(true);
        expect(tenantBResponse.request().headers()['x-tenant-id']).toBe(credentials.tenant_b);
        if (expectedAOperation) {
            await expect(queuePanel.getByText(expectedAOperation)).toHaveCount(0, { timeout: 15_000 });
        }
        await assertExpectedQueueEnabled(tenantBBody, fixture.tenant_b?.expected_enabled, queuePanel);
        if (fixture.tenant_b?.forbidden_text_absent) {
            await expect(queuePanel.getByText(fixture.tenant_b.forbidden_text_absent)).toHaveCount(0, { timeout: 15_000 });
        }
        if (fixture.tenant_b?.expected_empty) {
            const queue = tenantBBody.queue as Record<string, unknown>;
            expect(queue.entries).toEqual([]);
            expect(queue.total_count).toBe(0);
        }
        log('tenant_b_queue_loaded_without_tenant_a_leak', summarizeQueueBody(tenantBBody));

        const directUnauthorized = await page.evaluate(async ({ tenant }) => {
            const response = await fetch('/v1/graph/write-queue/recover', {
                method: 'POST',
                credentials: 'include',
                headers: { 'Content-Type': 'application/json', 'X-Tenant-ID': tenant },
                body: JSON.stringify({ limit: 1 }),
            });
            const text = await response.text();
            return {
                status: response.status,
                contentType: response.headers.get('content-type'),
                bodyPreview: text.slice(0, 160),
            };
        }, { tenant: 'not-owned-tenant-for-graph-queue-proof' });
        expect([401, 403]).toContain(directUnauthorized.status);
        expect(directUnauthorized.bodyPreview).not.toContain(credentials.tenant_a);
        expect(directUnauthorized.bodyPreview).not.toContain(credentials.tenant_b);
        log('direct_unowned_tenant_denied', directUnauthorized);

        if (credentials.viewer_email && credentials.viewer_password && credentials.viewer_tenant) {
            await page.getByRole('button', { name: /logout|sign out/i }).click();
            await loginAndOpen(page, credentials.viewer_email, credentials.viewer_password, log);
            await openGraphVisualization(page);
            const viewerQueuePanel = page.getByRole('region', { name: 'Graph Write Queue' });
            await selectTenantAndWaitForQueue(page, credentials.viewer_tenant, log);
            await expect(viewerQueuePanel.getByRole('button', { name: 'Recover pending' })).toBeDisabled({ timeout: 10_000 });
            await expect(viewerQueuePanel.getByRole('button', { name: 'Refresh' })).toBeEnabled({ timeout: 10_000 });
            log('viewer_actions_disabled', { tenant: credentials.viewer_tenant });
            await logoutIfAuthenticated(page, log);
        } else {
            log('viewer_disabled_case_skipped', { reason: 'viewer credentials not supplied' });
        }

        const flagOffTenant = credentials.flag_off_tenant;
        if (flagOffTenant) {
            await loginAndOpen(page, credentials.email, credentials.password, log);
            await openGraphVisualization(page);
            const flagQueuePanel = page.getByRole('region', { name: 'Graph Write Queue' });
            const flagResponse = await selectTenantAndWaitForQueue(page, flagOffTenant, log);
            const flagBody = await readResponseJson(flagResponse);
            log('flag_off_queue_response', summarizeQueueBody(flagBody));
            if (flagResponse.ok()) {
                await expect(flagQueuePanel.getByText('Legacy audit status / durable queue disabled')).toBeVisible({ timeout: 15_000 });
            } else {
                await expect(flagQueuePanel.getByRole('alert')).toBeVisible({ timeout: 15_000 });
                if (fixture.flag_off?.expected_message) {
                    await expect(flagQueuePanel.getByText(fixture.flag_off.expected_message).first()).toBeVisible({ timeout: 15_000 });
                }
            }
        } else {
            log('flag_off_case_skipped', { reason: 'flag_off_tenant not supplied' });
        }

        await test.info().attach('graph-write-queue-real-events', {
            body: JSON.stringify(events, null, 2),
            contentType: 'application/json',
        });
    });
});

function readJson<T>(filename: string): T {
    return JSON.parse(readFileSync(filename, 'utf8')) as T;
}

function isGraphQueuePath(pathname: string): boolean {
    return pathname === '/v1/graph/write-queue'
        || pathname === '/v1/graph/write-queue/recover'
        || pathname === '/v1/graph/write-queue/retry';
}

async function loginAndOpen(
    page: Page,
    emailValue: string,
    passwordValue: string,
    log: (step: string, data?: Record<string, unknown>) => void,
): Promise<void> {
    await page.goto(frontendUrl, { waitUntil: 'domcontentloaded' });
    const email = page.getByLabel('Email');
    const tenantDropdown = page.locator('.tenant-selector-dropdown');
    const visibleSurface = await Promise.race([
        email.waitFor({ state: 'visible', timeout: 15_000 }).then(() => 'login' as const).catch(() => null),
        tenantDropdown.waitFor({ state: 'visible', timeout: 15_000 }).then(() => 'authenticated' as const).catch(() => null),
    ]);
    expect(visibleSurface, 'login page or authenticated tenant selector should become visible').toBeTruthy();
    if (visibleSurface === 'login') {
        await email.fill(emailValue);
        await page.getByLabel('Password').fill(passwordValue);
        const loginResponsePromise = page.waitForResponse((response) => response.url().includes('/api/auth/login'));
        await page.getByRole('button', { name: /sign in/i }).click();
        const loginResponse = await loginResponsePromise;
        log('login_response', { status: loginResponse.status() });
        expect(loginResponse.ok()).toBe(true);
    } else {
        log('already_authenticated');
    }
    await expect(tenantDropdown).toBeVisible({ timeout: 15_000 });
}

async function logoutIfAuthenticated(
    page: Page,
    log: (step: string, data?: Record<string, unknown>) => void,
): Promise<void> {
    const logoutButton = page.getByRole('button', { name: /logout|sign out/i });
    if (await logoutButton.isVisible().catch(() => false)) {
        const logoutResponsePromise = page.waitForResponse((response) => response.url().includes('/auth/logout')).catch(() => null);
        await logoutButton.click();
        const logoutResponse = await logoutResponsePromise;
        log('logout_response', { status: logoutResponse?.status() ?? null });
        await expect(page.getByLabel('Email')).toBeVisible({ timeout: 15_000 });
    }
}

async function openGraphVisualization(page: Page): Promise<void> {
    await page.locator('.nav-item').filter({ hasText: 'Graph Visualization' }).click();
    await expect(page.getByRole('heading', { name: 'Knowledge Graph' })).toBeVisible({ timeout: 15_000 });
    await expect(page.getByRole('heading', { name: 'Graph Write Queue' })).toBeVisible({ timeout: 15_000 });
}

async function selectTenantAndWaitForQueue(
    page: Page,
    tenantId: string,
    log: (step: string, data?: Record<string, unknown>) => void,
): Promise<PlaywrightResponse> {
    const tenantDropdown = page.locator('.tenant-selector-dropdown');
    const currentTenant = await tenantDropdown.inputValue().catch(() => '');
    const responsePromise = waitForGraphQueueResponse(page, 'GET', '/v1/graph/write-queue', tenantId);
    if (currentTenant === tenantId) {
        await page.getByRole('region', { name: 'Graph Write Queue' }).getByRole('button', { name: 'Refresh' }).click();
    } else {
        await tenantDropdown.selectOption(tenantId);
        await expect(tenantDropdown).toHaveValue(tenantId, { timeout: 10_000 });
    }
    const response = await responsePromise;
    const headers = response.request().headers();
    log('queue_fetch_completed', {
        tenant: tenantId,
        status: response.status(),
        tenantHeader: headers['x-tenant-id'] ?? null,
    });
    return response;
}

function waitForGraphQueueResponse(
    page: Page,
    method: string,
    pathname: string,
    tenantId?: string,
): Promise<PlaywrightResponse> {
    return page.waitForResponse((response) => {
        const url = new URL(response.url());
        const headers = response.request().headers();
        return url.pathname === pathname
            && response.request().method() === method
            && (!tenantId || headers['x-tenant-id'] === tenantId);
    }, { timeout: 45_000 });
}


async function assertExpectedQueueEnabled(
    body: Record<string, unknown>,
    expectedEnabled: boolean | undefined,
    queuePanel: ReturnType<Page['getByRole']>,
): Promise<void> {
    if (expectedEnabled === undefined) {
        return;
    }
    expect(extractQueueEnabled(body)).toBe(expectedEnabled);
    if (expectedEnabled) {
        await expect(queuePanel.getByText('Durable queue enabled')).toBeVisible({ timeout: 15_000 });
    } else {
        await expect(queuePanel.getByText('Legacy audit status / durable queue disabled')).toBeVisible({ timeout: 15_000 });
    }
}

async function postGraphQueueAction(
    page: Page,
    tenantId: string,
    path: '/v1/graph/write-queue/recover' | '/v1/graph/write-queue/retry',
    body: Record<string, unknown>,
): Promise<DirectActionResult> {
    return await page.evaluate(async ({ tenant, endpoint, payload }) => {
        const response = await fetch(endpoint, {
            method: 'POST',
            credentials: 'include',
            headers: { 'Content-Type': 'application/json', 'X-Tenant-ID': tenant },
            body: JSON.stringify(payload),
        });
        const text = await response.text();
        return {
            status: response.status,
            contentType: response.headers.get('content-type'),
            bodyPreview: text.slice(0, 160),
        };
    }, { tenant: tenantId, endpoint: path, payload: body });
}

async function readResponseJson(response: PlaywrightResponse): Promise<Record<string, unknown>> {
    return await response.json().catch(() => ({})) as Record<string, unknown>;
}

function extractQueueEnabled(body: Record<string, unknown>): boolean | undefined {
    const queue = typeof body.queue === 'object' && body.queue !== null ? body.queue as Record<string, unknown> : {};
    return typeof queue.enabled === 'boolean' ? queue.enabled : undefined;
}

function summarizeQueueBody(body: Record<string, unknown>): Record<string, unknown> {
    const queue = typeof body.queue === 'object' && body.queue !== null ? body.queue as Record<string, unknown> : {};
    const entries = Array.isArray(queue.entries) ? queue.entries as Array<Record<string, unknown>> : [];
    return {
        status: body.status,
        tenant_id: body.tenant_id,
        enabled: queue.enabled,
        pending_count: queue.pending_count,
        running_count: queue.running_count,
        completed_count: queue.completed_count,
        failed_count: queue.failed_count,
        total_count: queue.total_count,
        entry_count: entries.length,
        operation_ids: entries.slice(0, 8).map((entry) => entry.operation_id),
    };
}

function summarizeActionBody(body: Record<string, unknown>): Record<string, unknown> {
    return {
        status: body.status,
        tenant_id: body.tenant_id,
        recovered_count: body.recovered_count,
        failed_count: body.failed_count,
        operation_id: body.operation_id,
    };
}
