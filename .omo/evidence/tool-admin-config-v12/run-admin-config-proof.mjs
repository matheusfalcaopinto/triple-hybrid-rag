#!/usr/bin/env node
import { createRequire } from 'node:module';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import path from 'node:path';

const require = createRequire(path.resolve('dashboard/frontend/package.json'));
const { chromium } = require('playwright');

const artifactDir = process.env.THR_ADMIN_CONFIG_V12_ARTIFACT_DIR || '.sisyphus/evidence/tool-admin-config-v12';
const credentialsPath = process.env.THR_REAL_FLOW_OPS_CREDENTIALS_FILE || process.env.THR_REAL_FLOW_CREDENTIALS_FILE;
const memberCredentialsPath = process.env.THR_ADMIN_CONFIG_MEMBER_CREDENTIALS_FILE || '';
const frontendUrl = process.env.THR_REAL_FLOW_FRONTEND_URL || 'https://127.0.0.1:5183';
const backendUrl = process.env.THR_REAL_FLOW_BACKEND_URL || 'http://127.0.0.1:8019';
const phase = process.env.THR_ADMIN_CONFIG_V12_PHASE || process.argv.find((arg) => arg.startsWith('--phase='))?.slice('--phase='.length) || 'prepare';
const requireMember = process.env.THR_ADMIN_CONFIG_REQUIRE_MEMBER === '1';
const allowExistingTenant = process.env.THR_ADMIN_CONFIG_ALLOW_EXISTING_TENANT === '1';
const nonce = process.env.THR_ADMIN_CONFIG_V12_NONCE || Date.now().toString(36);
const tenantId = process.env.THR_ADMIN_CONFIG_V12_TENANT || `admin-config-v12-${nonce}`.toLowerCase().replace(/[^a-z0-9-]/g, '-').slice(0, 63).replace(/-$/, 'a');
const foreignTenantId = process.env.THR_ADMIN_CONFIG_V12_FOREIGN_TENANT || `foreign-config-v12-${nonce}`.toLowerCase().replace(/[^a-z0-9-]/g, '-').slice(0, 63).replace(/-$/, 'a');
const eventsPath = path.join(artifactDir, phase === 'run' ? 'admin-config-v12-events.json' : 'admin-config-v12-prepare-events.json');
const screenshotPath = path.join(artifactDir, 'admin-config-v12-final.png');
const statePath = path.join(artifactDir, 'admin-config-v12-state.json');

mkdirSync(artifactDir, { recursive: true });
const events = [];

function sanitize(value) {
  if (Array.isArray(value)) return value.map(sanitize);
  if (value && typeof value === 'object') {
    return Object.fromEntries(Object.entries(value).map(([key, val]) => {
      if (/password|token|secret|api[_-]?key|session|cookie/i.test(key)) return [key, '[redacted]'];
      return [key, sanitize(val)];
    }));
  }
  if (typeof value === 'string') {
    return value.replace(/(password|token|secret|api[_-]?key|session|cookie)([^\n\r:=>]*[:=> ]+)[^\s,&}]+/gi, '$1$2[redacted]');
  }
  return value;
}
function log(step, data = {}) {
  const event = { step, at: new Date().toISOString(), ...sanitize(data) };
  events.push(event);
  writeFileSync(eventsPath, JSON.stringify(events, null, 2), 'utf8');
  process.stdout.write(`${step} ${JSON.stringify(event)}\n`);
}
function stableHash(value) {
  return createHash('sha256').update(JSON.stringify(value)).digest('hex');
}
function loadCredentials(filePath, label) {
  if (!filePath || !existsSync(filePath)) throw new Error(`${label} credentials fixture path is required`);
  const credentials = JSON.parse(readFileSync(filePath, 'utf8'));
  for (const key of ['email', 'password']) {
    if (!credentials[key]) throw new Error(`${label} credentials fixture missing ${key}`);
  }
  return credentials;
}
async function loginPage(browser, credentials, label) {
  const context = await browser.newContext({ ignoreHTTPSErrors: true, baseURL: frontendUrl });
  const page = await context.newPage();
  page.on('requestfailed', (request) => log(`${label}_request_failed`, { url: request.url(), failure: request.failure()?.errorText }));
  page.on('console', (message) => { if (message.type() === 'error') log(`${label}_browser_console_error`, { text: message.text().slice(0, 500) }); });
  await page.goto(frontendUrl, { waitUntil: 'domcontentloaded', timeout: 30000 });
  await page.getByLabel('Email').fill(credentials.email);
  await page.getByLabel('Password').fill(credentials.password);
  const loginResponsePromise = page.waitForResponse((response) => response.url().includes('/api/auth/login'), { timeout: 30000 });
  await page.getByRole('button', { name: /sign in/i }).click();
  const loginResponse = await loginResponsePromise;
  log(`${label}_login_response`, { status: loginResponse.status(), ok: loginResponse.ok() });
  if (!loginResponse.ok()) throw new Error(`${label} login failed with ${loginResponse.status()}`);
  return { context, page };
}
async function pageApi(page, endpoint, { tenant, method = 'GET', body } = {}) {
  return await page.evaluate(async ({ endpoint, tenant, method, body }) => {
    const headers = {};
    if (tenant) headers['X-Tenant-ID'] = tenant;
    if (body !== undefined) headers['Content-Type'] = 'application/json';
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
  }, { endpoint, tenant, method, body });
}
function assertStatus(result, expected, label) {
  if (result.status !== expected) {
    throw new Error(`${label} expected HTTP ${expected}, got ${result.status}: ${JSON.stringify(result.payload).slice(0, 1000)}`);
  }
}
function assertOneOf(result, expected, label) {
  if (!expected.includes(result.status)) {
    throw new Error(`${label} expected HTTP ${expected.join('/')}, got ${result.status}: ${JSON.stringify(result.payload).slice(0, 1000)}`);
  }
}
function auditRows(payload) {
  return Array.isArray(payload?.audit_history) ? payload.audit_history : [];
}
function assertAuditContains(payload, keys, label) {
  const present = new Set(auditRows(payload).map((row) => row.config_key).filter(Boolean));
  for (const key of keys) {
    if (!present.has(key)) throw new Error(`${label} audit history missing ${key}: ${JSON.stringify(auditRows(payload)).slice(0, 1000)}`);
  }
}
function assertConfigValues(payload, expected, label) {
  for (const [key, value] of Object.entries(expected)) {
    if (payload?.config?.[key]?.value !== value) {
      throw new Error(`${label} config ${key} did not read expected value: ${JSON.stringify(payload?.config?.[key]).slice(0, 1000)}`);
    }
  }
}
function pickLlmUpdates(modelsPayload) {
  const llm = modelsPayload?.models?.find((model) => model.id === 'llm');
  if (!llm) throw new Error(`admin models response lacks llm group: ${JSON.stringify(modelsPayload).slice(0, 1000)}`);
  const values = llm.values || {};
  const updates = {};
  for (const key of ['rag_llm_provider', 'rag_ollama_model']) {
    const value = values[key];
    if (typeof value === 'string' && value.trim()) updates[key] = value;
  }
  if (!Object.keys(updates).length) throw new Error(`llm group has no non-empty safe current values: ${JSON.stringify(values).slice(0, 1000)}`);
  return updates;
}
function validWizardPayload() {
  return {
    ingestion: { sourceType: 'local', fileTypes: ['md'], chunkSize: 384, chunkOverlap: 32 },
    embedding: { embedProvider: 'ollama', embedModel: '', embedDimensions: 1024, taskType: 'retrieval.passage' },
    graph: { graphEnabled: false, entityExtractionModel: '', maxEntities: 100 },
    retrieval: { lexicalWeight: 0.7, semanticWeight: 0.8, graphWeight: 1.0, topK: 10, fusionMethod: 'rrf' },
    reranking: { rerankEnabled: false, rerankProvider: '', mmrDiversity: 0.7, maxResults: 10 },
  };
}
function expectedWizardOverrides() {
  return {
    rag_parent_chunk_tokens: 384,
    rag_chunk_overlap_tokens: 32,
    rag_embed_provider: 'ollama',
    rag_embed_dim_store: 1024,
    rag_graph_enabled: false,
    rag_entity_extraction_enabled: false,
    rag_lexical_weight: 0.7,
    rag_semantic_weight: 0.8,
    rag_graph_weight: 1.0,
    rag_lexical_top_k: 10,
    rag_semantic_top_k: 10,
    rag_graph_top_k: 10,
    rag_rerank_top_k: 10,
    rag_final_top_k: 10,
    rag_rerank_enabled: false,
    rag_multistage_rerank_enabled: false,
    rag_rerank_mmr_lambda: 0.7,
    rag_diversity_mmr_lambda: 0.7,
  };
}

if (phase !== 'run') {
  log('prepared', {
    phase,
    artifactDir,
    frontendUrl,
    backendUrl,
    tenantId,
    foreignTenantId,
    runner: 'admin-config-v12',
    noRequestsMade: true,
    positiveWizardReadbackPrepared: true,
    memberDenialPrepared: true,
    allowExistingTenant,
  });
  process.exit(0);
}

let browser;
try {
  if (!credentialsPath) throw new Error('THR_REAL_FLOW_OPS_CREDENTIALS_FILE is required for run phase');
  const adminCredentials = loadCredentials(credentialsPath, 'admin');
  if (requireMember && !memberCredentialsPath) throw new Error('member credentials required by THR_ADMIN_CONFIG_REQUIRE_MEMBER=1');
  log('start', {
    phase,
    frontendUrl,
    backendUrl,
    tenantId,
    foreignTenantId,
    memberFixturePresent: Boolean(memberCredentialsPath),
    allowExistingTenant,
    validWizardPayloadHash: stableHash(validWizardPayload()),
    expectedWizardOverridesHash: stableHash(expectedWizardOverrides()),
  });
  browser = await chromium.launch({ headless: true });
  const { page: adminPage, context: adminContext } = await loginPage(browser, adminCredentials, 'admin');

  const createTenant = await pageApi(adminPage, '/api/tenants', {
    method: 'POST',
    body: { id: tenantId, display_name: `Admin Config V12 ${nonce}` },
  });
  log('create_synthetic_tenant', { status: createTenant.status, ok: createTenant.ok, payload: createTenant.payload });
  if (createTenant.status === 409 && !allowExistingTenant) {
    throw new Error(`synthetic tenant already exists; refusing to mutate existing tenant ${tenantId}`);
  }
  assertOneOf(createTenant, allowExistingTenant ? [200, 409] : [200], 'create synthetic tenant');

  const tenants = await pageApi(adminPage, '/api/tenants');
  log('list_tenants_after_create', { status: tenants.status, count: Array.isArray(tenants.payload) ? tenants.payload.length : null });
  assertStatus(tenants, 200, 'list tenants');
  if (!Array.isArray(tenants.payload) || !tenants.payload.some((tenant) => tenant.id === tenantId)) {
    throw new Error(`synthetic tenant not visible to admin after create: ${JSON.stringify(tenants.payload).slice(0, 1000)}`);
  }

  const originalConfig = await pageApi(adminPage, '/api/config', { tenant: tenantId });
  log('api_config_original_synthetic_tenant', { status: originalConfig.status, auditCount: auditRows(originalConfig.payload).length });
  assertStatus(originalConfig, 200, 'original synthetic tenant config');
  if (!allowExistingTenant && auditRows(originalConfig.payload).length !== 0) {
    throw new Error(`new synthetic tenant had pre-existing audit rows; refusing writes: ${JSON.stringify(auditRows(originalConfig.payload)).slice(0, 1000)}`);
  }

  const foreignWizard = await pageApi(adminPage, '/v1/wizard/deploy', { tenant: foreignTenantId, method: 'POST', body: validWizardPayload() });
  log('wizard_foreign_tenant_rejected_before_writes', { status: foreignWizard.status, payload: foreignWizard.payload });
  assertOneOf(foreignWizard, [403, 404], 'wizard foreign tenant rejection before writes');

  let memberResult = { status: 'skipped', reason: 'member credentials fixture not supplied' };
  if (memberCredentialsPath) {
    const memberCredentials = loadCredentials(memberCredentialsPath, 'member');
    const { page: memberPage, context: memberContext } = await loginPage(browser, memberCredentials, 'member');
    const memberTenant = memberCredentials.tenant || memberCredentials.tenant_a || tenantId;
    const memberWizard = await pageApi(memberPage, '/v1/wizard/deploy', { tenant: memberTenant, method: 'POST', body: validWizardPayload() });
    log('wizard_member_rejected_before_writes', { status: memberWizard.status, payload: memberWizard.payload, tenant: memberTenant });
    assertStatus(memberWizard, 403, 'wizard member rejection before writes');
    await memberContext.close();
    memberResult = { status: 'passed', tenant: memberTenant };
  } else if (requireMember) {
    throw new Error('member credentials fixture missing while member denial is required');
  }

  const currentModels = await pageApi(adminPage, '/v1/admin/models', { tenant: tenantId });
  log('admin_models_current', { status: currentModels.status, payload: currentModels.payload });
  assertStatus(currentModels, 200, 'admin models current');
  const llmUpdates = pickLlmUpdates(currentModels.payload);
  log('selected_llm_updates', { keys: Object.keys(llmUpdates), valuesHash: stableHash(llmUpdates) });

  const save = await pageApi(adminPage, '/v1/admin/models/llm', { tenant: tenantId, method: 'PUT', body: { updates: llmUpdates } });
  log('save_llm_same_current_values', { status: save.status, payload: save.payload });
  assertStatus(save, 200, 'save llm same current values');
  if (save.payload?.status !== 'saved' || save.payload?.model_id !== 'llm') {
    throw new Error(`save llm response missing saved/model_id: ${JSON.stringify(save.payload).slice(0, 1000)}`);
  }
  assertAuditContains(save.payload, Object.keys(llmUpdates), 'save response');

  const configAfterSave = await pageApi(adminPage, '/api/config', { tenant: tenantId });
  log('api_config_after_llm_save', { status: configAfterSave.status, keys: Object.keys(llmUpdates), auditCount: auditRows(configAfterSave.payload).length });
  assertStatus(configAfterSave, 200, 'api config after llm save');
  assertConfigValues(configAfterSave.payload, llmUpdates, 'after llm save');
  assertAuditContains(configAfterSave.payload, Object.keys(llmUpdates), 'config after llm save');

  const wizard = await pageApi(adminPage, '/v1/wizard/deploy', { tenant: tenantId, method: 'POST', body: validWizardPayload() });
  log('wizard_positive_synthetic_tenant', { status: wizard.status, payload: wizard.payload });
  assertStatus(wizard, 200, 'wizard positive synthetic tenant');
  const wizardKeys = Array.isArray(wizard.payload?.applied_keys) ? wizard.payload.applied_keys : [];
  const expectedWizard = expectedWizardOverrides();
  const expectedWizardKeys = Object.keys(expectedWizard).sort();
  if (wizard.payload?.status !== 'applied' || !expectedWizardKeys.every((key) => wizardKeys.includes(key))) {
    throw new Error(`wizard response missing applied expected keys: ${JSON.stringify(wizard.payload).slice(0, 1000)}`);
  }
  if (wizard.payload?.audit_record?.tenant_id !== tenantId || wizard.payload?.audit_record?.env_mutated !== false || wizard.payload?.audit_record?.external_services_started !== false) {
    throw new Error(`wizard audit record does not prove bounded local write: ${JSON.stringify(wizard.payload?.audit_record).slice(0, 1000)}`);
  }

  const configAfterWizard = await pageApi(adminPage, '/api/config', { tenant: tenantId });
  log('api_config_after_wizard', { status: configAfterWizard.status, wizardKeys: expectedWizardKeys, auditCount: auditRows(configAfterWizard.payload).length });
  assertStatus(configAfterWizard, 200, 'api config after wizard');
  assertConfigValues(configAfterWizard.payload, expectedWizard, 'after wizard');
  assertAuditContains(configAfterWizard.payload, [...Object.keys(llmUpdates), ...expectedWizardKeys], 'config after wizard');

  const tenantBConfig = await pageApi(adminPage, '/api/config', { tenant: adminCredentials.tenant_b });
  log('tenant_b_config_isolation', { status: tenantBConfig.status, auditCount: auditRows(tenantBConfig.payload).length });
  assertStatus(tenantBConfig, 200, 'tenant B config isolation read');
  if (auditRows(tenantBConfig.payload).some((row) => row.tenant_id === tenantId)) {
    throw new Error('tenant B audit history leaked synthetic tenant rows');
  }

  const resetWizard = await pageApi(adminPage, '/api/config/reset', { tenant: tenantId, method: 'POST', body: { keys: expectedWizardKeys } });
  log('reset_wizard_keys', { status: resetWizard.status, payload: resetWizard.payload });
  assertStatus(resetWizard, 200, 'reset wizard keys');
  const resetWizardKeys = Array.isArray(resetWizard.payload?.reset_keys) ? resetWizard.payload.reset_keys.sort() : [];
  if (!expectedWizardKeys.every((key) => resetWizardKeys.includes(key))) {
    throw new Error(`wizard reset did not include expected keys: ${JSON.stringify(resetWizard.payload).slice(0, 1000)}`);
  }

  const resetLlm = await pageApi(adminPage, '/v1/admin/models/reset', { tenant: tenantId, method: 'POST', body: { model_ids: ['llm'] } });
  log('reset_llm_group', { status: resetLlm.status, payload: resetLlm.payload });
  assertStatus(resetLlm, 200, 'reset llm group');
  if (resetLlm.payload?.status !== 'reset' || !Array.isArray(resetLlm.payload?.reset_keys)) {
    throw new Error(`reset response missing reset keys: ${JSON.stringify(resetLlm.payload).slice(0, 1000)}`);
  }

  const configAfterReset = await pageApi(adminPage, '/api/config', { tenant: tenantId });
  log('api_config_after_targeted_resets', { status: configAfterReset.status, auditCount: auditRows(configAfterReset.payload).length });
  assertStatus(configAfterReset, 200, 'api config after targeted resets');

  await adminPage.screenshot({ path: screenshotPath, fullPage: true });
  const state = {
    tenantId,
    foreignTenantId,
    llmUpdateKeys: Object.keys(llmUpdates),
    wizardKeys: expectedWizardKeys,
    memberResult,
    originalAuditCount: auditRows(originalConfig.payload).length,
    completedAt: new Date().toISOString(),
  };
  writeFileSync(statePath, JSON.stringify(state, null, 2), 'utf8');
  log('complete', { statePath, screenshotPath, ...state });
  await adminContext.close();
  await browser.close();
} catch (error) {
  if (browser) {
    try { await browser.close(); } catch {}
  }
  log('error', { message: error instanceof Error ? error.message : String(error) });
  process.exit(1);
}
