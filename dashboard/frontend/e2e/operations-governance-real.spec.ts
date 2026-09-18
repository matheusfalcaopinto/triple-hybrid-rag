import { expect, test, type Page, type Response as PlaywrightResponse } from '@playwright/test';
import { mkdirSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';

interface RealFlowCredentials {
    email: string;
    password: string;
    tenant_a: string;
    tenant_b: string;
}

const enabled = process.env.THR_REAL_OPS_E2E === '1';
const adminCredentialsPath = process.env.THR_REAL_OPS_ADMIN_CREDENTIALS_FILE;
const regularCredentialsPath = process.env.THR_REAL_FLOW_CREDENTIALS_FILE;
const frontendUrl = process.env.THR_REAL_FLOW_FRONTEND_URL ?? 'https://127.0.0.1:5183';
const artifactDir = process.env.THR_REAL_FLOW_ARTIFACT_DIR ?? mkdtempSync(path.join(tmpdir(), 'thr-real-ops-'));

test.skip(!enabled, 'Set THR_REAL_OPS_E2E=1 with admin credentials to run real Operations browser checks.');

function readCredentials(filePath: string | undefined, name: string): RealFlowCredentials {
    expect(filePath, `${name} is required`).toBeTruthy();
    return JSON.parse(readFileSync(filePath as string, 'utf8')) as RealFlowCredentials;
}

async function jsonBody(response: PlaywrightResponse): Promise<Record<string, unknown>> {
    return await response.json().catch(async () => ({ text: (await response.text().catch(() => '')).slice(0, 2_000) }));
}

function eventLogger(name: string) {
    const events: Array<Record<string, unknown>> = [];
    mkdirSync(artifactDir, { recursive: true });
    const artifactPath = path.join(artifactDir, `${name}.json`);
    const persist = () => writeFileSync(artifactPath, JSON.stringify(events, null, 2), 'utf8');
    const logResponse = async (step: string, response: PlaywrightResponse) => {
        const body = await jsonBody(response);
        events.push({ step, status: response.status(), ok: response.ok(), body });
        persist();
        return body;
    };
    const logEvent = (step: string, data: Record<string, unknown>) => {
        events.push({ step, ...data });
        persist();
    };
    return { events, artifactPath, logResponse, logEvent };
}

async function login(page: Page, credentials: RealFlowCredentials, tenantId: string) {
    await page.goto(frontendUrl, { waitUntil: 'domcontentloaded' });
    await page.getByLabel('Email').fill(credentials.email);
    await page.getByLabel('Password').fill(credentials.password);
    await page.getByRole('button', { name: /sign in/i }).click();
    await expect(page.locator('.sidebar-logo h1')).toHaveText('Triple-Hybrid-RAG', { timeout: 15_000 });
    await page.locator('.tenant-selector-dropdown').selectOption(tenantId);
}

function statusResponse(page: Page, suffix: string) {
    return page.waitForResponse((response) => response.url().endsWith(suffix));
}

test('checks Operations status and persisted Vault governance across tenants', async ({ page }) => {
    test.setTimeout(180_000);
    const credentials = readCredentials(adminCredentialsPath, 'THR_REAL_OPS_ADMIN_CREDENTIALS_FILE');
    const { events, logResponse, logEvent } = eventLogger('real-operations-governance-events');
    const tenantA = credentials.tenant_a;
    const tenantB = credentials.tenant_b;

    await login(page, credentials, tenantA);
    await page.getByRole('button', { name: 'Operations' }).click();
    await expect(page.getByRole('heading', { name: 'Operations & Governance' })).toBeVisible({ timeout: 20_000 });

    const mcpPromise = statusResponse(page, '/v1/mcp/status');
    const tlsPromise = statusResponse(page, '/v1/security/tls/status');
    const ratePromise = statusResponse(page, '/v1/admin/rate-limit/status');
    const platformsPromise = statusResponse(page, '/v1/agents/dual-platform/platforms');
    await page.getByRole('button', { name: 'Refresh statuses' }).click();
    const [mcp, tls, rate, platforms] = await Promise.all([mcpPromise, tlsPromise, ratePromise, platformsPromise]);
    const mcpBody = await logResponse('mcp_status_tenant_a', mcp);
    const tlsBody = await logResponse('tls_status_tenant_a', tls);
    const rateBody = await logResponse('rate_limit_status_tenant_a', rate);
    const platformsBody = await logResponse('dual_platform_status_tenant_a', platforms);
    expect(mcp.ok(), JSON.stringify(mcpBody).slice(0, 1_000)).toBe(true);
    expect(tls.ok(), JSON.stringify(tlsBody).slice(0, 1_000)).toBe(true);
    expect(rate.ok(), JSON.stringify(rateBody).slice(0, 1_000)).toBe(true);
    expect(platforms.ok(), JSON.stringify(platformsBody).slice(0, 1_000)).toBe(true);

    const dockerPromise = statusResponse(page, '/v1/admin/docker/status');
    await page.getByRole('button', { name: 'Reload Docker' }).click();
    const dockerBody = await logResponse('docker_status_tenant_a', await dockerPromise);
    expect(dockerBody).toHaveProperty('docker_runtime');

    const policyPromise = statusResponse(page, '/v1/vault-governance/policy');
    await page.getByRole('button', { name: 'Reload policy' }).click();
    const policyBody = await logResponse('vault_policy_tenant_a', await policyPromise);
    expect(policyBody.tenant_id).toBe(tenantA);

    const vaultCard = page.locator('.card', { has: page.getByRole('heading', { name: 'Vault governance' }) }).first();
    await vaultCard.getByLabel('Source').selectOption('snapshot_export');
    const vaultPostPromise = page.waitForResponse((response) => response.url().endsWith('/v1/vault-governance/reports') && response.request().method() === 'POST');
    await page.getByRole('button', { name: 'Run vault governance report' }).click();
    const vaultPost = await vaultPostPromise;
    const vaultBody = await logResponse('vault_report_post_tenant_a', vaultPost);
    expect(vaultPost.ok(), JSON.stringify(vaultBody).slice(0, 1_200)).toBe(true);
    expect(vaultBody.tenant_id).toBe(tenantA);
    expect(vaultBody.source).toBe('snapshot_export');
    expect(vaultBody.persisted, JSON.stringify(vaultBody).slice(0, 1_200)).toBe(true);
    const reportId = String(vaultBody.report_id ?? '');
    expect(reportId, JSON.stringify(vaultBody).slice(0, 1_200)).toContain('vault-governance-report:');
    await expect(page.getByText(reportId).first()).toBeVisible({ timeout: 10_000 });

    const vaultListPromise = page.waitForResponse((response) => response.url().includes('/v1/vault-governance/reports?') && response.request().method() === 'GET');
    await page.getByRole('button', { name: 'Reload vault reports' }).click();
    const vaultListBody = await logResponse('vault_reports_list_tenant_a', await vaultListPromise);
    const reportsA = Array.isArray(vaultListBody.reports) ? vaultListBody.reports as Array<Record<string, unknown>> : [];
    expect(reportsA.some((report) => report.report_id === reportId), JSON.stringify(vaultListBody).slice(0, 1_200)).toBe(true);

    const vaultReloadPromise = page.waitForResponse((response) => response.url().endsWith(`/v1/vault-governance/reports/${encodeURIComponent(reportId)}`));
    await page.getByRole('button', { name: 'Reload selected vault report' }).click();
    const vaultReloadBody = await logResponse('vault_report_reload_tenant_a', await vaultReloadPromise);
    expect((vaultReloadBody.report as Record<string, unknown> | undefined)?.report_id).toBe(reportId);
    await page.screenshot({ path: path.join(artifactDir, 'real-operations-tenant-a.png'), fullPage: true });

    await page.locator('.tenant-selector-dropdown').selectOption(tenantB);
    await expect(page.getByText(reportId)).toHaveCount(0, { timeout: 10_000 });
    const tenantBListPromise = page.waitForResponse((response) => response.url().includes('/v1/vault-governance/reports?') && response.request().method() === 'GET');
    await page.getByRole('button', { name: 'Reload vault reports' }).click();
    const tenantBListBody = await logResponse('vault_reports_list_tenant_b', await tenantBListPromise);
    const reportsB = Array.isArray(tenantBListBody.reports) ? tenantBListBody.reports as Array<Record<string, unknown>> : [];
    expect(reportsB.some((report) => report.report_id === reportId), JSON.stringify(tenantBListBody).slice(0, 1_200)).toBe(false);
    expect(reportsB.every((report) => !report.tenant_id || report.tenant_id === tenantB), JSON.stringify(tenantBListBody).slice(0, 1_200)).toBe(true);
    await page.screenshot({ path: path.join(artifactDir, 'real-operations-tenant-b.png'), fullPage: true });

    logEvent('screenshots', {
        tenant_a: path.join(artifactDir, 'real-operations-tenant-a.png'),
        tenant_b: path.join(artifactDir, 'real-operations-tenant-b.png'),
    });

    await test.info().attach('real-operations-governance-events', {
        body: JSON.stringify({ artifactDir, events }, null, 2),
        contentType: 'application/json',
    });
});

test('regular member sees explicit forbidden response for profile mutation', async ({ page }) => {
    test.setTimeout(60_000);
    const credentials = readCredentials(regularCredentialsPath, 'THR_REAL_FLOW_CREDENTIALS_FILE');
    const { events, logEvent } = eventLogger('real-regular-profile-rbac-events');
    await login(page, credentials, credentials.tenant_a);

    const result = await page.evaluate(async () => {
        const listResponse = await fetch('/v1/llm-profiles?kind=llm', { credentials: 'include' });
        const listBody = await listResponse.json().catch(async () => ({ text: await listResponse.text() }));
        const profiles = Array.isArray(listBody?.profiles) ? listBody.profiles : [];
        const profile = profiles.find((item: { is_active?: boolean }) => item.is_active) ?? profiles[0];
        if (!profile?.id) {
            return { list_status: listResponse.status, patch_status: null, patch_body: { reason: 'no_profile_returned' } };
        }
        const patchResponse = await fetch(`/v1/llm-profiles/${encodeURIComponent(profile.id)}`, {
            method: 'PATCH',
            credentials: 'include',
            headers: { 'content-type': 'application/json' },
            body: JSON.stringify({ display_name: 'forbidden-regular-member-mutation-probe' }),
        });
        const patchBody = await patchResponse.json().catch(async () => ({ text: await patchResponse.text() }));
        return { list_status: listResponse.status, patch_status: patchResponse.status, patch_body: patchBody };
    });
    logEvent('regular_profile_mutation', result as Record<string, unknown>);
    expect(result.list_status).toBe(200);
    expect(result.patch_status, JSON.stringify(result).slice(0, 1_200)).toBe(403);
    expect(JSON.stringify(result.patch_body).toLowerCase()).toMatch(/forbidden|permission|role|admin|maintainer|not authorized/);

    await test.info().attach('real-regular-profile-rbac-events', {
        body: JSON.stringify({ artifactDir, events }, null, 2),
        contentType: 'application/json',
    });
});
