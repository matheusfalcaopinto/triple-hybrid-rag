#!/usr/bin/env node
import { createRequire } from 'node:module';
import { createHash, randomUUID } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import path from 'node:path';

const require = createRequire(path.resolve('dashboard/frontend/package.json'));
const { chromium } = require('playwright');

const artifactDir = process.env.THR_ANALYTICS_V11_ARTIFACT_DIR || '.sisyphus/evidence/tool-analytics-v11';
const credentialsPath = process.env.THR_REAL_FLOW_OPS_CREDENTIALS_FILE || process.env.THR_REAL_FLOW_CREDENTIALS_FILE;
const frontendUrl = process.env.THR_REAL_FLOW_FRONTEND_URL || 'https://127.0.0.1:5183';
const backendUrl = process.env.THR_REAL_FLOW_BACKEND_URL || 'https://127.0.0.1:8019';
const phase = process.env.THR_ANALYTICS_V11_PHASE || process.argv.find((arg) => arg.startsWith('--phase='))?.slice('--phase='.length) || 'submit-and-read';
const statePath = process.env.THR_ANALYTICS_V11_STATE || path.join(artifactDir, 'analytics-v11-state.json');
const eventsPath = path.join(artifactDir, phase === 'read-existing' ? 'analytics-v11-read-existing-events.json' : 'analytics-v11-events.json');
const screenshotPath = path.join(artifactDir, phase === 'read-existing' ? 'analytics-v11-read-existing-final.png' : 'analytics-v11-final.png');

mkdirSync(artifactDir, { recursive: true });
const events = [];
const log = (step, data = {}) => {
  const event = { step, at: new Date().toISOString(), ...data };
  events.push(event);
  writeFileSync(eventsPath, JSON.stringify(events, null, 2), 'utf8');
  process.stdout.write(`${step} ${JSON.stringify(data)}\n`);
};
const fail = async (browser, message, data = {}) => {
  log('failure', { message, ...data });
  if (browser) await browser.close().catch(() => undefined);
  process.exitCode = 1;
  throw new Error(message);
};
const stableHash = (value) => createHash('sha256').update(JSON.stringify(value)).digest('hex');

if (!credentialsPath || !existsSync(credentialsPath)) {
  throw new Error('credentials fixture path is required via THR_REAL_FLOW_OPS_CREDENTIALS_FILE or THR_REAL_FLOW_CREDENTIALS_FILE');
}
const credentials = JSON.parse(readFileSync(credentialsPath, 'utf8'));
for (const key of ['email', 'password', 'tenant_a', 'tenant_b']) {
  if (!credentials[key]) throw new Error(`credentials fixture missing ${key}`);
}

const runNonce = Date.now().toString(36);
const runIds = phase === 'read-existing' && existsSync(statePath)
  ? JSON.parse(readFileSync(statePath, 'utf8')).runIds
  : {
      copulaValid: `analytics-v11-copula-valid-${runNonce}-${randomUUID()}`,
      copulaInvalid: `analytics-v11-copula-invalid-${runNonce}-${randomUUID()}`,
      causalInvalid: `analytics-v11-causal-invalid-${runNonce}-${randomUUID()}`,
    };

const validCopulaPayload = {
  left_samples: [0.11, 0.2, 0.31, 0.44, 0.59, 0.73, 0.88, 1.03],
  right_samples: [0.09, 0.22, 0.29, 0.48, 0.55, 0.78, 0.83, 1.08],
  family: 'gaussian',
  tail: 'both',
  quantile: 0.8,
  rolling_window: 3,
};
const invalidCopulaPayload = {
  left_samples: [1, 2, 3],
  right_samples: [],
  family: 'gaussian',
  tail: 'both',
  quantile: 0.8,
  rolling_window: 3,
};
const invalidCausalPayload = {
  nodes: [],
  query: 'outcome',
  evidence: {},
  interventions: {},
};

async function pageApi(page, endpoint, { tenant, method = 'GET', body, runId } = {}) {
  return await page.evaluate(async ({ endpoint, tenant, method, body, runId }) => {
    const headers = { 'X-Tenant-ID': tenant };
    if (body !== undefined) headers['Content-Type'] = 'application/json';
    if (runId) headers['X-Analytics-Run-ID'] = runId;
    const response = await fetch(endpoint, {
      method,
      credentials: 'include',
      headers,
      body: body === undefined ? undefined : JSON.stringify(body),
    });
    const text = await response.text();
    let payload = null;
    try { payload = text ? JSON.parse(text) : null; } catch { payload = { parse_error: text.slice(0, 500) }; }
    return { status: response.status, ok: response.ok, payload };
  }, { endpoint, tenant, method, body, runId });
}

function assertHttp(result, expectedStatus, label) {
  if (result.status !== expectedStatus) {
    throw new Error(`${label} expected HTTP ${expectedStatus}, got ${result.status}: ${JSON.stringify(result.payload).slice(0, 1000)}`);
  }
}
function assertCompletedRun(result, runId, engine, label) {
  assertHttp(result, 200, label);
  const run = result.payload?.analytics_run;
  if (!run || run.run_id !== runId || run.status !== 'completed' || run.persisted !== true || run.function_name !== engine) {
    throw new Error(`${label} did not return completed persisted ${engine} run: ${JSON.stringify(result.payload).slice(0, 1000)}`);
  }
}
function assertFailedRun(result, runId, engine, label) {
  assertHttp(result, 200, label);
  const run = result.payload?.analytics_run;
  if (!run || run.run_id !== runId || run.status !== 'failed' || run.persisted !== true || run.function_name !== engine) {
    throw new Error(`${label} did not return failed persisted ${engine} run: ${JSON.stringify(result.payload).slice(0, 1000)}`);
  }
  if (result.payload?.response && Object.keys(result.payload.response).length > 0) {
    throw new Error(`${label} persisted invalid output payload: ${JSON.stringify(result.payload.response).slice(0, 1000)}`);
  }
}
function assertValidCopulaResponse(result, runId) {
  assertHttp(result, 200, 'valid copula submit');
  if (result.payload?.engine !== 'copula' || result.payload?.status !== 'ok') {
    throw new Error(`valid copula response missing ok engine: ${JSON.stringify(result.payload).slice(0, 1000)}`);
  }
  const run = result.payload.analytics_run;
  if (!run || run.run_id !== runId || run.status !== 'completed' || run.persisted !== true) {
    throw new Error(`valid copula response missing completed persisted run: ${JSON.stringify(result.payload).slice(0, 1000)}`);
  }
  const resultBody = result.payload.result;
  if (!resultBody?.upper || !resultBody?.lower || resultBody.external_services_used !== false) {
    throw new Error(`valid copula tail=both did not include upper/lower local result: ${JSON.stringify(resultBody).slice(0, 1000)}`);
  }
}
function assertInvalidSubmit(result, expectedReasonPrefix, label) {
  assertHttp(result, 422, label);
  const reason = result.payload?.detail?.reason;
  if (typeof reason !== 'string' || !reason.startsWith(expectedReasonPrefix)) {
    throw new Error(`${label} missing expected reason prefix ${expectedReasonPrefix}: ${JSON.stringify(result.payload).slice(0, 1000)}`);
  }
  if (result.payload?.result || result.payload?.analytics_run) {
    throw new Error(`${label} returned output/run in invalid submit response: ${JSON.stringify(result.payload).slice(0, 1000)}`);
  }
}

let browser;
try {
  log('start', {
    phase,
    frontendUrl,
    backendUrl,
    tenantA: credentials.tenant_a,
    tenantB: credentials.tenant_b,
    credentialsFilePresent: true,
    payloadHashes: {
      validCopula: stableHash(validCopulaPayload),
      invalidCopula: stableHash(invalidCopulaPayload),
      invalidCausal: stableHash(invalidCausalPayload),
    },
  });
  browser = await chromium.launch({ headless: true });
  const context = await browser.newContext({ ignoreHTTPSErrors: true, baseURL: frontendUrl });
  const page = await context.newPage();
  page.on('requestfailed', (request) => log('request_failed', { url: request.url(), failure: request.failure()?.errorText }));
  page.on('console', (message) => { if (message.type() === 'error') log('browser_console_error', { text: message.text().slice(0, 500) }); });

  await page.goto(frontendUrl, { waitUntil: 'domcontentloaded', timeout: 30000 });
  await page.getByLabel('Email').fill(credentials.email);
  await page.getByLabel('Password').fill(credentials.password);
  const loginResponsePromise = page.waitForResponse((response) => response.url().includes('/api/auth/login'), { timeout: 30000 });
  await page.getByRole('button', { name: /sign in/i }).click();
  const loginResponse = await loginResponsePromise;
  log('login_response', { status: loginResponse.status(), ok: loginResponse.ok() });
  if (!loginResponse.ok()) throw new Error(`login failed with ${loginResponse.status()}`);
  await page.locator('.tenant-selector-dropdown').selectOption(credentials.tenant_a);
  log('tenant_selected', { tenant: credentials.tenant_a });

  if (phase !== 'read-existing') {
    const validCopula = await pageApi(page, '/v1/analytics/copula', {
      tenant: credentials.tenant_a,
      method: 'POST',
      body: validCopulaPayload,
      runId: runIds.copulaValid,
    });
    log('valid_copula_submit', { status: validCopula.status, runId: runIds.copulaValid, body: validCopula.payload });
    assertValidCopulaResponse(validCopula, runIds.copulaValid);

    const invalidCopula = await pageApi(page, '/v1/analytics/copula', {
      tenant: credentials.tenant_a,
      method: 'POST',
      body: invalidCopulaPayload,
      runId: runIds.copulaInvalid,
    });
    log('invalid_copula_submit', { status: invalidCopula.status, runId: runIds.copulaInvalid, body: invalidCopula.payload });
    assertInvalidSubmit(invalidCopula, 'invalid_copula_input', 'invalid copula submit');

    const invalidCausal = await pageApi(page, '/v1/analytics/causal', {
      tenant: credentials.tenant_a,
      method: 'POST',
      body: invalidCausalPayload,
      runId: runIds.causalInvalid,
    });
    log('invalid_causal_submit', { status: invalidCausal.status, runId: runIds.causalInvalid, body: invalidCausal.payload });
    assertInvalidSubmit(invalidCausal, 'invalid_causal_input', 'invalid causal submit');

    writeFileSync(statePath, JSON.stringify({ runIds, tenantA: credentials.tenant_a, tenantB: credentials.tenant_b, createdAt: new Date().toISOString() }, null, 2), 'utf8');
    log('state_written', { statePath, runIds });
  }

  const readValidA = await pageApi(page, `/v1/analytics/runs/${encodeURIComponent(runIds.copulaValid)}`, { tenant: credentials.tenant_a });
  log('read_valid_copula_tenant_a', { status: readValidA.status, body: readValidA.payload });
  assertCompletedRun(readValidA, runIds.copulaValid, 'copula', 'read valid copula tenant A');
  if (!readValidA.payload?.response?.result?.upper || !readValidA.payload?.response?.result?.lower) {
    throw new Error(`durable valid copula read lacks upper/lower result: ${JSON.stringify(readValidA.payload).slice(0, 1000)}`);
  }

  const readInvalidCopulaA = await pageApi(page, `/v1/analytics/runs/${encodeURIComponent(runIds.copulaInvalid)}`, { tenant: credentials.tenant_a });
  log('read_invalid_copula_tenant_a', { status: readInvalidCopulaA.status, body: readInvalidCopulaA.payload });
  assertFailedRun(readInvalidCopulaA, runIds.copulaInvalid, 'copula', 'read invalid copula tenant A');

  const readInvalidCausalA = await pageApi(page, `/v1/analytics/runs/${encodeURIComponent(runIds.causalInvalid)}`, { tenant: credentials.tenant_a });
  log('read_invalid_causal_tenant_a', { status: readInvalidCausalA.status, body: readInvalidCausalA.payload });
  assertFailedRun(readInvalidCausalA, runIds.causalInvalid, 'causal', 'read invalid causal tenant A');

  for (const [label, runId] of Object.entries(runIds)) {
    const denied = await pageApi(page, `/v1/analytics/runs/${encodeURIComponent(runId)}`, { tenant: credentials.tenant_b });
    log('tenant_b_denied', { label, runId, status: denied.status, body: denied.payload });
    if (![403, 404].includes(denied.status)) {
      throw new Error(`tenant B must not read tenant A ${label}; got ${denied.status}: ${JSON.stringify(denied.payload).slice(0, 1000)}`);
    }
  }

  await page.screenshot({ path: screenshotPath, fullPage: true });
  log('complete', { eventsPath, screenshotPath, statePath, phase });
  await browser.close();
} catch (error) {
  if (browser) {
    try { await browser.close(); } catch {}
  }
  log('error', { message: error instanceof Error ? error.message : String(error) });
  process.exit(1);
}
