import playwright from '../../../dashboard/frontend/node_modules/playwright/index.js';
const { chromium } = playwright;
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import path from 'node:path';

const artifactDir = path.resolve('.sisyphus/evidence/tool-ops-v9');
const credentialsPath = process.env.THR_REAL_FLOW_OPS_CREDENTIALS_FILE
  ?? '/mnt/nvme1tb/.thr-completion-tmp-20260907/real-flow-ops-admin-credentials.json';
const frontendUrl = process.env.THR_REAL_FLOW_FRONTEND_URL ?? 'https://127.0.0.1:5183';
const backendUrl = process.env.THR_REAL_FLOW_BACKEND_URL ?? 'https://127.0.0.1:8019';
const eventsPath = path.join(artifactDir, 'ops-vault-mcp-tls-rate-events.json');
const screenshotPath = path.join(artifactDir, 'ops-vault-mcp-tls-rate-final.png');
const runStartedAtMs = Date.now();

mkdirSync(artifactDir, { recursive: true });

/** @type {Array<Record<string, unknown>>} */
const events = [];
function scrub(value) {
  if (typeof value === 'string') {
    return value.replace(/(password|token|secret|api[_-]?key|session|cookie)([^\n\r:=>]*[:=> ]+)[^\s,&}]+/gi, '$1$2[redacted]');
  }
  if (Array.isArray(value)) return value.map(scrub);
  if (value && typeof value === 'object') {
    return Object.fromEntries(Object.entries(value).map(([k, v]) => {
      if (/password|token|secret|api[_-]?key|session|cookie/i.test(k)) return [k, '[redacted]'];
      return [k, scrub(v)];
    }));
  }
  return value;
}
function log(step, data = {}) {
  events.push({ step, at: new Date().toISOString(), ...scrub(data) });
  writeFileSync(eventsPath, JSON.stringify(events, null, 2), 'utf8');
}
function requireTruthy(value, message) {
  if (!value) throw new Error(message);
  return value;
}
async function expectVisible(locator, label, timeout = 15000) {
  await locator.waitFor({ state: 'visible', timeout });
  log('visible', { label });
}
async function api(page, endpoint, { method = 'GET', tenant, body } = {}) {
  return await page.evaluate(async ({ endpoint, method, tenant, body }) => {
    const response = await fetch(endpoint, {
      method,
      credentials: 'include',
      headers: {
        ...(tenant ? { 'X-Tenant-ID': tenant } : {}),
        ...(body ? { 'Content-Type': 'application/json' } : {}),
      },
      body: body ? JSON.stringify(body) : undefined,
    });
    const contentType = response.headers.get('content-type') || '';
    const payload = contentType.includes('application/json') ? await response.json().catch(() => ({})) : await response.text();
    return { status: response.status, ok: response.ok, payload };
  }, { endpoint, method, tenant, body });
}

const credentials = JSON.parse(readFileSync(credentialsPath, 'utf8'));
const email = requireTruthy(credentials.email, 'credentials.email missing');
const password = requireTruthy(credentials.password, 'credentials.password missing');
const tenantA = requireTruthy(credentials.tenant_a, 'credentials.tenant_a missing');
const tenantB = requireTruthy(credentials.tenant_b, 'credentials.tenant_b missing');

log('start', { frontendUrl, backendUrl, tenantA, tenantB, credentialsFilePresent: true, validInputExpected: true });

const browser = await chromium.launch({ headless: true });
const context = await browser.newContext({ ignoreHTTPSErrors: true, baseURL: frontendUrl });
const page = await context.newPage();
page.on('requestfailed', (request) => {
  log('request_failed', { url: request.url(), failure: request.failure()?.errorText });
});
page.on('console', (message) => {
  if (message.type() === 'error') log('browser_console_error', { text: message.text().slice(0, 500) });
});

try {
  await page.goto(frontendUrl, { waitUntil: 'domcontentloaded', timeout: 30000 });
  await expectVisible(page.getByLabel('Email'), 'login email');
  await page.getByLabel('Email').fill(email);
  await page.getByLabel('Password').fill(password);
  const loginResponsePromise = page.waitForResponse((response) => response.url().includes('/api/auth/login'), { timeout: 30000 });
  await page.getByRole('button', { name: /sign in/i }).click();
  const loginResponse = await loginResponsePromise;
  log('login_response', { status: loginResponse.status(), ok: loginResponse.ok() });
  if (!loginResponse.ok()) throw new Error(`login failed with ${loginResponse.status()}`);

  const tenantSelector = page.locator('.tenant-selector-dropdown');
  await expectVisible(tenantSelector, 'tenant selector');
  await tenantSelector.selectOption(tenantA);
  await tenantSelector.waitFor({ state: 'visible', timeout: 10000 });
  log('tenant_selected', { tenant: await tenantSelector.inputValue() });

  await page.locator('nav.sidebar-nav').getByText('Operations', { exact: true }).click();
  await expectVisible(page.getByRole('heading', { name: 'Operations & Governance' }), 'Operations & Governance');
  await expectVisible(page.getByRole('heading', { name: 'MCP status endpoint' }), 'MCP status endpoint');
  await expectVisible(page.getByRole('heading', { name: 'TLS status endpoint' }), 'TLS status endpoint');
  await expectVisible(page.getByRole('heading', { name: 'Rate-limit status endpoint' }), 'Rate-limit status endpoint');
  await expectVisible(page.getByRole('heading', { name: 'Vault governance' }), 'Vault governance');

  const statusEndpoints = ['/v1/mcp/status', '/v1/security/tls/status', '/v1/admin/rate-limit/status'];
  for (const endpoint of statusEndpoints) {
    const resultA = await api(page, endpoint, { tenant: tenantA });
    log('status_endpoint_tenant_a', { endpoint, status: resultA.status, ok: resultA.ok, payload: resultA.payload });
    if (!resultA.ok) throw new Error(`${endpoint} tenant A failed with ${resultA.status}`);
  }

  const vaultSource = page.locator('select.form-select').filter({ has: page.locator('option[value="snapshot_export"]') });
  if (!(await vaultSource.count())) throw new Error('snapshot_export selector missing');
  await vaultSource.first().selectOption('snapshot_export');
  log('vault_source_selected', { source: 'snapshot_export' });
  const requiredFrontmatter = page.getByPlaceholder('tenant_id, source');
  if (!(await requiredFrontmatter.count())) throw new Error('vault required frontmatter input missing');
  await requiredFrontmatter.fill('tenant_id, source');
  log('vault_required_frontmatter_set', { value: 'tenant_id, source' });
  const materializeCheckbox = page.locator('label').filter({ hasText: /materialize/i }).locator('input[type=checkbox]');
  if (!(await materializeCheckbox.count())) throw new Error('vault materialize checkbox missing');
  await materializeCheckbox.first().check();
  if (!(await materializeCheckbox.first().isChecked())) throw new Error('vault materialize checkbox did not stay checked');
  log('vault_materialize_checked', { checked: true });
  await page.getByRole('button', { name: 'Run vault governance report' }).click();
  await expectVisible(page.getByText(/Vault governance report returned/), 'vault report response', 30000);
  const vaultReportA = await api(page, '/v1/vault-governance/reports?limit=20', { tenant: tenantA });
  log('vault_reports_tenant_a_after_run', { status: vaultReportA.status, ok: vaultReportA.ok, payload: vaultReportA.payload });
  if (!vaultReportA.ok) throw new Error(`tenant A vault history failed ${vaultReportA.status}`);
  const reportsA = Array.isArray(vaultReportA.payload?.reports) ? vaultReportA.payload.reports : [];
  const selectedReport = reportsA.find((report) => {
    const createdAt = Date.parse(String(report.created_at || ''));
    return Number.isFinite(createdAt) && createdAt >= runStartedAtMs - 5000;
  });
  if (!selectedReport?.report_id) throw new Error('no fresh persisted tenant A vault report found after run');
  const reportPayload = selectedReport.report ?? {};
  const nestedReport = reportPayload.report ?? {};
  const violations = nestedReport.violations ?? {};
  const materializedState = reportPayload.materialized ?? selectedReport.materialized ?? {};
  const materializedPath = materializedState.path ?? reportPayload.materialized_path ?? selectedReport.materialized_path;
  const materializedCreated = materializedState.created === true || materializedState.enabled === true || materializedState.written === true;
  const materializedFiles = Array.isArray(materializedState.written_files) ? materializedState.written_files.length : 0;
  if (selectedReport.outcome !== 'pass' && reportPayload.status !== 'pass' && nestedReport.passed !== true) {
    throw new Error(`fresh tenant A vault report did not pass: ${JSON.stringify(selectedReport).slice(0, 1000)}`);
  }
  if (!materializedPath && !materializedCreated && materializedFiles < 1 && reportPayload.materialized !== true) {
    throw new Error(`fresh tenant A vault report did not prove materialization: ${JSON.stringify(selectedReport).slice(0, 1000)}`);
  }
  if (JSON.stringify(violations).includes('missing_agent_schema')) {
    throw new Error(`fresh tenant A vault report still reports missing_agent_schema: ${JSON.stringify(selectedReport).slice(0, 1000)}`);
  }
  log('fresh_vault_report_passed', { report_id: selectedReport.report_id, outcome: selectedReport.outcome, status: reportPayload.status, passed: nestedReport.passed, materializedPath: Boolean(materializedPath), materializedCreated, materializedFiles, materialized: reportPayload.materialized === true });

  await page.reload({ waitUntil: 'domcontentloaded', timeout: 30000 });
  await expectVisible(page.locator('nav.sidebar-nav'), 'sidebar after reload');
  await page.locator('nav.sidebar-nav').getByText('Operations', { exact: true }).click();
  await expectVisible(page.getByRole('heading', { name: 'Operations & Governance' }), 'Operations & Governance after reload');
  const vaultReportReloaded = await api(page, `/v1/vault-governance/reports/${encodeURIComponent(selectedReport.report_id)}`, { tenant: tenantA });
  log('vault_report_reload_tenant_a', { status: vaultReportReloaded.status, ok: vaultReportReloaded.ok, report_id: selectedReport.report_id, payload: vaultReportReloaded.payload });
  if (!vaultReportReloaded.ok) throw new Error(`tenant A vault reload failed ${vaultReportReloaded.status}`);
  const reloaded = vaultReportReloaded.payload?.report ?? vaultReportReloaded.payload;
  const reloadedPayload = reloaded.report ?? {};
  const reloadedNestedReport = reloadedPayload.report ?? {};
  if (reloaded.outcome !== 'pass' && reloadedPayload.status !== 'pass' && reloadedNestedReport.passed !== true) {
    throw new Error(`reloaded tenant A vault report did not pass: ${JSON.stringify(reloaded).slice(0, 1000)}`);
  }
  if (JSON.stringify(reloadedNestedReport.violations ?? {}).includes('missing_agent_schema')) {
    throw new Error(`reloaded tenant A vault report still reports missing_agent_schema: ${JSON.stringify(reloaded).slice(0, 1000)}`);
  }

  const vaultReportBList = await api(page, '/v1/vault-governance/reports?limit=20', { tenant: tenantB });
  log('vault_reports_tenant_b_isolation', { status: vaultReportBList.status, ok: vaultReportBList.ok, payload: vaultReportBList.payload });
  if (!vaultReportBList.ok) throw new Error(`tenant B vault history failed ${vaultReportBList.status}`);
  const reportsB = Array.isArray(vaultReportBList.payload?.reports) ? vaultReportBList.payload.reports : [];
  if (reportsB.some((report) => report.report_id === selectedReport.report_id)) {
    throw new Error('tenant B can see tenant A vault report id');
  }

  const tenantSelectorAfterReload = page.locator('.tenant-selector-dropdown');
  await tenantSelectorAfterReload.selectOption(tenantB);
  await tenantSelectorAfterReload.waitFor({ state: 'visible', timeout: 10000 });
  log('tenant_switched', { tenant: await tenantSelectorAfterReload.inputValue() });
  for (const endpoint of statusEndpoints) {
    const resultB = await api(page, endpoint, { tenant: tenantB });
    log('status_endpoint_tenant_b', { endpoint, status: resultB.status, ok: resultB.ok, payload: resultB.payload });
    if (!resultB.ok) throw new Error(`${endpoint} tenant B failed with ${resultB.status}`);
  }

  await page.screenshot({ path: screenshotPath, fullPage: true });
  log('complete', { screenshotPath, eventsPath });
} catch (error) {
  await page.screenshot({ path: path.join(artifactDir, 'ops-vault-mcp-tls-rate-failure.png'), fullPage: true }).catch(() => {});
  log('failure', { message: error instanceof Error ? error.message : String(error) });
  throw error;
} finally {
  await context.close().catch(() => {});
  await browser.close().catch(() => {});
}
